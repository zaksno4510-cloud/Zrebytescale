"""切り抜きの、半透明の無い段々の縁を、なめらかな 1 本の線として読む（rim）"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
import cutout as C  # noqa: E402

from zrebytescale import rim  # noqa: E402
from zrebytescale.crop import crop  # noqa: E402
from zrebytescale.draw.enlargefolder import one  # noqa: E402


@pytest.fixture(scope="module")
def cut():
    img, mask = C.paint(1, 96)
    return C.cut(img, mask), mask


def test_pixels_stay_inside_or_outside(cut):
    a = cut[0][..., 3]
    big = rim.read(a).draw((a.shape[1] * 5, a.shape[0] * 5))
    assert ((big[2::5, 2::5] > 127) != (a > 127)).sum() <= 2          # どの画素の真ん中も、中は中、外は外
    back = cv2.resize(big, a.shape[::-1], interpolation=cv2.INTER_AREA)
    assert ((back > 127) != (a > 127)).mean() < .01                                # 縮めて戻すと、もとの段々
    assert abs(float(big.mean()) - float(a.mean())) < .01 * float(a.mean())        # 太りも痩せもしない


@pytest.mark.slow
@pytest.mark.parametrize("way", ["auto", "kirei"])
def test_steps_are_gone(cut, way):
    x, mask = cut
    y = one(x, 4, way)[0]
    new, old = C.off(y[..., 3], mask), C.off(cv2.resize(x[..., 3], None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC), mask)
    assert new[2] < .65 * old[2] and new[0] < .8 * old[0]
    rim_ = (y[..., 3] > 128) & (cv2.erode(y[..., 3], np.ones((3, 3))) < 128)
    assert (y[..., :3][rim_].max(1) < 5).mean() < .02                              # 外枠が広がった所に、見えない黒が出ない


@pytest.mark.parametrize("run", [4, 11, 23, 40])
def test_a_slow_slope_becomes_a_straight_line(run):
    a = np.zeros((60, 160), np.uint8)
    for x in range(160):
        a[int(round(30 + (x - 80.3) / run)):, x] = 255
    big = rim.read(a).draw((1280, 480))
    top = (big > 127).argmax(0)[160:1120] / 8
    t = np.arange(160, 1120) / 8
    assert np.abs(top - np.polyval(np.polyfit(t, top, 1), t)).max() < .125         # 段は 1 px。残りは、8 倍に描いた 1 画素より小さい


def test_one_pixel_hair_is_not_lost():
    a = np.zeros((40, 40), np.uint8)
    for i in range(5, 35):
        a[i, i] = 255
    big = rim.read(a).draw((240, 240))
    # 両端の 1 画素は、先がとがるので半分まで
    assert cv2.connectedComponents(np.uint8(big > 127))[0] == 2 and all(big[6 * i + 3, 6 * i + 3] > 127 for i in range(6, 34))
    assert .7 < float(big.sum()) / 36 / float(a.sum()) < 1.3


def test_soft_edges_are_left_alone(cut):
    soft = cv2.GaussianBlur(cut[0], (0, 0), .7)
    assert not rim.stepped(soft[..., 3]) and rim.stepped(cut[0][..., 3])
    big = np.zeros((192, 192, 4), np.uint8)
    assert rim.finish(big, soft) is big
    full = np.dstack([cut[0][..., :3], np.full((96, 96), 255, np.uint8)])
    assert rim.finish(big, full) is big


def test_a_picture_of_few_colours_gets_no_new_ones():
    x = np.zeros((80, 80, 4), np.uint8)
    yy, xx = np.mgrid[:80, :80]
    x[(yy - 40) ** 2 + (xx - 38) ** 2 < 30 ** 2] = (200, 60, 50, 255)
    x[(yy - 40) ** 2 + (xx - 38) ** 2 < 15 ** 2] = (240, 220, 90, 255)
    y, told = one(x, 4)
    assert told["way"] == "色数のまま" and {tuple(c) for c in y.reshape(-1, 4).tolist()} <= {tuple(c) for c in x.reshape(-1, 4).tolist()}
    y_, x_ = np.nonzero((y[..., 3] > 0) & (cv2.erode(y[..., 3], np.ones((3, 3))) == 0))
    far = np.hypot((y_ + .5) / 4 - .5 - 40, (x_ + .5) / 4 - .5 - 38)
    assert far.std() < .2


@pytest.mark.slow
def test_crop_follows_the_same_line(cut):
    x, _ = cut
    whole, (part, _) = one(x, 4, "kirei")[0], crop(x, (20, 16, 40, 40), 4, method="kirei")
    assert np.abs(whole[64:224, 80:240, 3].astype(int) - part[..., 3]).mean() < 1.5
