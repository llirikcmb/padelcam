import cv2
import numpy as np
import pytest

from padelcam.media import video


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    """A 2 s, 10 fps clip whose frame n is filled with grey level n."""
    path = tmp_path_factory.mktemp("v") / "clip.mp4"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    for n in range(20):
        w.write(np.full((48, 64, 3), n * 10, dtype=np.uint8))
    w.release()
    return path


def test_probe(clip):
    info = video.probe(clip)
    assert (info.width, info.height, info.frames) == (64, 48, 20)
    assert info.fps == pytest.approx(10.0)
    assert info.duration_s == pytest.approx(2.0)


def test_frames_step_and_range(clip):
    got = list(video.frames(clip, step=5, start_s=0.5, end_s=1.8))
    assert [f.index for f in got] == [5, 10, 15]
    assert [round(f.t_s, 1) for f in got] == [0.5, 1.0, 1.5]
    # mp4v is lossy but flat grey frames survive well enough to tell apart
    assert abs(int(got[1].image.mean()) - 100) < 8


def test_still(clip):
    img = video.still(clip, 1.0)
    assert img.shape == (48, 64, 3)


def test_probe_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        video.probe(tmp_path / "nope.mp4")


def test_prefetch_keeps_order_and_works_ahead(clip):
    frames = video.frames(clip, step=2)
    got = list(video.prefetch(frames, lambda f: int(f.image.mean()), ahead=3))
    assert [f.index for f, _ in got] == list(range(0, 20, 2))
    assert all(abs(m - f.index * 10) < 8 for f, m in got)


def test_prefetch_hands_on_an_error_and_can_stop_early():
    def items():
        yield 1
        yield 2
        raise ValueError("bad frame")

    it = video.prefetch(items())
    assert next(it) == (1, None)
    with pytest.raises(ValueError, match="bad frame"):
        list(it)
    endless = video.prefetch(iter(range(10**9)), ahead=2)
    assert [next(endless)[0] for _ in range(3)] == [0, 1, 2]
    endless.close()  # the thread stops


def test_frames_at_reads_the_wanted_frames_in_order(clip):
    got = list(video.frames_at(clip, [3, 7, 15]))
    assert [f for f, _ in got] == [3, 7, 15]
    assert all(abs(int(im.mean()) - f * 10) < 8 for f, im in got)


def test_share_gives_every_use_its_frames(clip):
    def indices(frames):
        return [f.index for f in frames]

    got = video.share(video.frames(clip), [(1, indices), (3, indices)], ahead=2)
    assert got == [list(range(20)), list(range(0, 20, 3))]


def test_share_raises_a_use_error_and_stops_the_others(clip):
    def bad(frames):
        next(iter(frames))
        raise RuntimeError("no GPU")

    with pytest.raises(RuntimeError, match="no GPU"):
        video.share(video.frames(clip), [(1, list), (1, bad)], ahead=1)
