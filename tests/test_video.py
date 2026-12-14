import cv2
import numpy as np
import pytest

from padelcam import video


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
