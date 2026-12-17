import cv2
import numpy as np

from padelcam.ball.contrast import Buffer, contrast

BLUE = (160, 90, 30)  # BGR court floor
YELLOW = (60, 230, 220)


def floor(ball=None, alpha=1.0, size=(120, 160)):
    im = np.full((*size, 3), BLUE, np.uint8)
    if ball is not None:
        top = im.copy()
        cv2.circle(top, ball, 5, YELLOW, -1)
        im = cv2.addWeighted(top, alpha, im, 1 - alpha, 0)
    return im


def test_an_opaque_ball_stands_out_and_a_reflection_does_not():
    bg = [floor() for _ in range(4)]
    solid = contrast(floor((80, 60)), bg, 81.0, 59.0)
    ghost = contrast(floor((80, 60), alpha=0.2), bg, 81.0, 59.0)
    assert solid > 150
    assert ghost < 60
    assert np.isnan(contrast(floor((80, 60)), bg, 2.0, 59.0))  # off the edge
    assert np.isnan(contrast(floor((80, 60)), [], 80.0, 60.0))


def test_the_buffer_measures_every_row_against_frames_around_it():
    fps = 10.0  # background frames at -4, -2, +2, +4
    n = 12
    frames = [floor((20 + 10 * k, 60)) for k in range(n)]  # a moving ball
    buf = Buffer(fps)
    out = []
    for k, _ in enumerate(buf.tap(iter(frames))):
        buf.push(k, [(20 + 10 * k, 60)])
        out.extend(buf.ready())
    out.extend(buf.flush())
    assert [k for k, _, _ in out] == list(range(n))
    assert all(v[0] > 150 for _, _, v in out)
