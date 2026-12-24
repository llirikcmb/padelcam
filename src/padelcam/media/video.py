"""Offline frame source: a recording read at a chosen rate.

The pipeline is offline by design (brief, section 1): it reads a file from
start to end, optionally every n-th frame, and yields frames with their
index and timestamp. Nothing here knows about cameras or RTSP.
"""

from __future__ import annotations

import queue
import threading
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import overload

import cv2
import numpy as np


@dataclass(frozen=True)
class VideoInfo:
    """Size, frame rate and length of a recording."""

    path: Path
    width: int
    height: int
    fps: float
    frames: int

    @property
    def duration_s(self) -> float:
        return self.frames / self.fps if self.fps else 0.0


@dataclass(frozen=True)
class Frame:
    """One decoded frame."""

    index: int  # frame number in the recording
    t_s: float  # seconds from the start of the recording
    image: np.ndarray  # BGR, full size


def probe(path: Path | str) -> VideoInfo:
    """Size, frame rate and length of a recording, without decoding it."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {path}")
    try:
        return VideoInfo(
            path=Path(path),
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            fps=float(cap.get(cv2.CAP_PROP_FPS)),
            frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        )
    finally:
        cap.release()


def frames(
    path: Path | str,
    step: int = 1,
    start_s: float = 0.0,
    end_s: float | None = None,
) -> Iterator[Frame]:
    """Yield every `step`-th frame between `start_s` and `end_s`.

    Seeking is by frame number, so the first frame is exact; decoding every
    frame and skipping is what keeps `step` exact as well.
    """
    if step < 1:
        raise ValueError("step must be 1 or more")
    info = probe(path)
    cap = cv2.VideoCapture(str(path))
    first = round(start_s * info.fps)
    last = info.frames if end_s is None else min(info.frames, int(end_s * info.fps))
    if first:
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    index = first
    try:
        while index < last:
            if (index - first) % step:  # decoded, but not converted to BGR
                if not cap.grab():
                    break
            else:
                ok, image = cap.read()
                if not ok:
                    break
                yield Frame(index=index, t_s=index / info.fps, image=image)
            index += 1
    finally:
        cap.release()


@overload
def prefetch[T](
    items: Iterable[T], work: None = None, ahead: int = 8
) -> Iterator[tuple[T, None]]: ...


@overload
def prefetch[T, U](
    items: Iterable[T], work: Callable[[T], U], ahead: int = 8
) -> Iterator[tuple[T, U]]: ...


def prefetch[T, U](
    items: Iterable[T], work: Callable[[T], U] | None = None, ahead: int = 8
) -> Iterator[tuple[T, U | None]]:
    """(item, work(item)) for each item, read and worked on in a thread of
    its own up to `ahead` items in advance, so that decoding and resizing on
    the CPU run while the caller waits on the GPU (OpenCV and PyTorch let go
    of the interpreter lock while they work). An error in the thread is
    raised here."""
    q: queue.Queue = queue.Queue(maxsize=ahead)
    done = object()
    stop = threading.Event()

    def run():
        try:
            for it in items:
                if stop.is_set():
                    return
                q.put((it, None if work is None else work(it)))
        except Exception as e:  # noqa: BLE001 - raised again in the caller
            q.put(e)
            return
        q.put(done)

    th = threading.Thread(target=run, daemon=True)
    th.start()
    try:
        while (got := q.get()) is not done:
            if isinstance(got, Exception):
                raise got
            yield got
    finally:
        stop.set()
        while th.is_alive():  # unblock a full queue
            try:
                q.get_nowait()
            except queue.Empty:
                th.join(0.05)


SEEK_FRAMES = 1500  # further ahead than this, seeking beats decoding through


def share[R](
    frames: Iterable[Frame],
    uses: list[tuple[int, Callable[[Iterator[Frame]], R]]],
    ahead: int = 16,
) -> list[R]:
    """Decode once, use many times: every (step, use) runs `use` on every
    step-th of `frames` (counted from the first), each in a thread of its
    own, and its result comes back in the same place. The uses work at the
    same time (one on the GPU while another waits for it or works on the
    CPU); a use that falls `ahead` frames behind holds the decoding up. An
    error in a use stops the others and is raised here."""
    done = object()
    failed = threading.Event()
    results: list = [None] * len(uses)
    errors: list[Exception] = []
    queues: list[queue.Queue] = [queue.Queue(maxsize=ahead) for _ in uses]
    finished = [threading.Event() for _ in uses]

    def stream(q: queue.Queue) -> Iterator[Frame]:
        while not failed.is_set():
            try:
                got = q.get(timeout=0.1)
            except queue.Empty:
                continue
            if got is done:
                return
            yield got

    def run(k: int, use: Callable[[Iterator[Frame]], R]) -> None:
        try:
            results[k] = use(stream(queues[k]))
        except Exception as e:  # noqa: BLE001 - raised again below
            errors.append(e)
            failed.set()
        finally:
            finished[k].set()

    def put(k: int, item) -> None:
        while not (failed.is_set() or finished[k].is_set()):
            try:
                queues[k].put(item, timeout=0.1)
                return
            except queue.Full:
                continue

    threads = [
        threading.Thread(target=run, args=(k, use), daemon=True)
        for k, (_, use) in enumerate(uses)
    ]
    for th in threads:
        th.start()
    try:
        for i, fr in enumerate(frames):
            if failed.is_set():
                break
            for k, (step, _) in enumerate(uses):
                if i % step == 0:
                    put(k, fr)
    except BaseException:
        failed.set()
        raise
    finally:
        for k in range(len(uses)):
            put(k, done)
        for th in threads:
            th.join()
    if errors:
        raise errors[0]
    return results


def frames_at(path: Path | str, wanted: list[int]) -> Iterator[tuple[int, np.ndarray]]:
    """(frame, image) for the wanted frames, in order, read straight
    through (a seek costs about as much as decoding a hundred frames), in a
    thread of its own (see prefetch)."""
    for got, _ in prefetch(_frames_at(path, wanted)):
        yield got


def _frames_at(path: Path | str, wanted: list[int]) -> Iterator[tuple[int, np.ndarray]]:
    cap = cv2.VideoCapture(str(path))
    pos = None
    for f in wanted:
        if pos is None or f < pos or f - pos > SEEK_FRAMES:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            pos = f
        while pos < f and cap.grab():
            pos += 1
        ok, im = cap.read()
        pos += 1
        if ok:
            yield f, im
    cap.release()


def still(path: Path | str, at_s: float) -> np.ndarray:
    """One frame at `at_s` seconds (the calibration editor, clean plates)."""
    for fr in frames(path, start_s=at_s):
        return fr.image
    raise ValueError(f"no frame at {at_s} s in {path}")
