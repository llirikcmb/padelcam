import numpy as np

from padelcam.people import appearance

TURF = (170, 95, 40)  # BGR


def person(shirt, shorts, size=(200, 80)):
    """A court patch with a person: shirt, shorts, skin legs."""
    h, w = size
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = TURF
    img[int(0.12 * h) : int(0.5 * h), 10 : w - 10] = shirt
    img[int(0.5 * h) : int(0.7 * h), 12 : w - 12] = shorts
    img[int(0.7 * h) :, 25 : w - 25] = (140, 170, 210)
    return img


PLATE = np.zeros((200, 80, 3), np.uint8)
PLATE[:] = TURF
BOX = (0, 0, 80, 200)


def test_same_clothes_close_different_far():
    red = appearance.describe(person((40, 40, 220), (30, 30, 30)), PLATE, BOX)
    red2 = appearance.describe(person((50, 45, 200), (35, 35, 35)), PLATE, BOX)
    navy = appearance.describe(person((90, 40, 30), (30, 30, 30)), PLATE, BOX)
    black = appearance.describe(person((25, 25, 25), (30, 30, 30)), PLATE, BOX)
    white = appearance.describe(person((235, 235, 235), (30, 30, 30)), PLATE, BOX)
    assert appearance.distance(red, red2) < 0.15
    for other in (navy, black, white):
        assert appearance.distance(red, other) > 0.5
    assert appearance.distance(black, white) > 0.5
    assert appearance.distance(navy, black) > 0.3


def test_turf_is_masked_out_by_the_plate():
    # a thin person: most of the crop is turf, which the plate removes
    img = PLATE.copy()
    img[25:100, 35:45] = (25, 25, 25)
    img[100:140, 35:45] = (30, 30, 30)
    d = appearance.describe(img, PLATE, (25, 0, 55, 200))
    assert d is None or d[: appearance.PART_DIM][-4:].sum() > 0.9  # achromatic
    without_plate = appearance.describe(img, None, (25, 0, 55, 200))
    assert without_plate is not None  # turf hue dominates without the plate


def test_small_or_hidden_box_has_no_descriptor():
    assert appearance.describe(PLATE, PLATE, BOX) is None  # nothing but turf
    assert (
        appearance.describe(person((40, 40, 220), (0, 0, 0)), PLATE, (0, 0, 6, 20))
        is None
    )


def test_encode_roundtrip_and_mean():
    a = appearance.describe(person((40, 40, 220), (30, 30, 30)), PLATE, BOX)
    b = appearance.decode(appearance.encode(a))
    assert appearance.distance(a, b) < 0.05
    m = appearance.mean([a, b])
    assert abs(m[: appearance.PART_DIM].sum() - 1) < 1e-5
