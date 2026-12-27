"""絵の一部を切り抜いて大きくする（crop）と、2 倍を超える拡大"""
import cv2
import numpy as np
import pytest
from test_auto import cel, off, rgba, small

from zrebytescale import auto as AU
from zrebytescale.cli import main
from zrebytescale.crop import CropError, box_of, crop


def test_the_box_is_read_in_px_and_in_shares():
    assert box_of("10,20,30,40", (200, 100)) == (10, 20, 30, 40)
    assert box_of("50%, 10％，25%,50%", (200, 100)) == (100, 10, 50, 50)
    for bad in ("1,2,3", "a,b,c,d", "0,0,1,40", "180,0,30,30", "-1,0,30,30", "nan,0,30,30", "inf,0,30,30"):
        with pytest.raises(CropError):
            box_of(bad, (200, 100))


@pytest.mark.slow
def test_a_small_part_grows_better_than_by_smoothing_and_than_by_drawing_alone():
    T = cel(1024)
    s = small(T, 4)
    x, y, w, h = 60, 80, 100, 80
    got, told = crop(rgba(s), (x, y, w, h), 4)
    true = T[y * 4:(y + h) * 4, x * 4:(x + w) * 4]
    assert got.shape == (320, 400, 4) and told["tried"]
    part = s[y:y + h, x:x + w]
    assert off(got[..., :3], true) < off(cv2.resize(part, (400, 320), interpolation=cv2.INTER_LANCZOS4), true) * .75
    alone, how = AU.enlarge(rgba(part), (400, 320))
    assert not how["tried"] or min(part.shape[:2]) / 2 >= AU.LEAST
    assert off(got[..., :3], true) <= off(alone[..., :3], true) * 1.05


@pytest.mark.parametrize("k", [1, 1.5, 2, 3, 5.5])
@pytest.mark.parametrize("box", [(0, 0, 40, 30), (216, 226, 40, 30)])
def test_every_size_and_corner_comes_out_whole(k, box):
    s = small(cel(512), 2)
    got, _ = crop(rgba(s), box, k)
    assert got.shape == (round(30 * k), round(40 * k), 4)
    back = cv2.resize(got[..., :3], (40, 30), interpolation=cv2.INTER_AREA)
    x, y, w, h = box
    assert off(back, s[y:y + h, x:x + w]) < 6, "同じ場所が、ずれずに写っている"


def test_a_clear_edge_in_the_part_or_only_around_it():
    a = np.zeros((200, 200, 4), np.uint8)
    cv2.circle(a, (100, 100), 70, (200, 60, 40, 255), -1, cv2.LINE_AA)
    a[80:120, 60:140, :3] = np.random.default_rng(0).integers(80, 200, (40, 80, 3))
    inner, _ = crop(a, (80, 80, 40, 40), 3)                              # 切り抜きの中には透明が無く、まわりにはある
    assert inner.shape == (120, 120, 4) and (inner[..., 3] == 255).all()
    rim, _ = crop(a, (20, 80, 40, 40), 3)
    assert rim[60, 2, 3] == 0 and rim[60, 117, 3] == 255


def test_the_command_writes_the_part_and_keeps_the_picture(tmp_path):
    src, out = tmp_path / "背景.png", tmp_path / "出力" / "窓.png"
    cv2.imencode(".png", cel(256))[1].tofile(src)
    was = src.read_bytes()
    assert main(["crop", str(src), "-o", str(out), "--box", "25%,25%,50,40", "--width", "150"]) == 0
    assert cv2.imdecode(np.fromfile(out, np.uint8), 1).shape == (120, 150, 3) and src.read_bytes() == was
    assert main(["crop", str(src), "-o", str(out), "--box", "250,250,50,40"]) == 2
    assert main(["crop", str(src), "-o", str(src), "--box", "10,10,50,40"]) == 2
    assert src.read_bytes() == was


@pytest.mark.slow
@pytest.mark.parametrize("method", ["auto", "kirei"])
@pytest.mark.parametrize("box,k", [((60, 40, 7, 5), 73.), ((0, 0, 6, 6), 40.), ((122, 121, 6, 7), 200.)])
def test_a_few_pixels_grow_hundreds_of_times_without_moving(method, box, k):
    s = small(cel(512), 4)
    x, y, w, h = box
    got, _ = crop(rgba(s), box, k, method=method)
    assert got.shape == (round(h * k), round(w * k), 4) and (got[..., 3] == 255).all()
    eight, _ = crop(rgba(s), (max(x - 4, 0), max(y - 4, 0), min(x + w + 4, 128) - max(x - 4, 0), min(y + h + 4, 128) - max(y - 4, 0)), 8, method=method)
    a, b = (x - max(x - 4, 0)) * 8, (y - max(y - 4, 0)) * 8
    near = eight[b:b + 8 * h, a:a + 8 * w, :3]
    assert off(cv2.resize(got[..., :3], (8 * w, 8 * h), interpolation=cv2.INTER_AREA), near) < 3, "8 倍の時の絵と、同じ形・同じ場所"


def test_the_edge_stays_crisp_however_near():
    t = np.full((1280, 1280, 3), 230, np.uint8)
    cv2.circle(t, (640, 640), 300, (60, 40, 90), -1, cv2.LINE_AA)
    s = cv2.resize(t, (64, 64), interpolation=cv2.INTER_AREA)
    box, k = (44, 29, 6, 6), 160.                                        # 右のふち（47 画素目）を、6×6 画素だけ
    got, _ = crop(rgba(s), box, k, method="kirei")
    row = np.float32(got[480, :, :3]).mean(1)
    true = np.float32(t[(29 + 3) * 20, 44 * 20:50 * 20]).mean(1)

    def step(q, n):                                                      # 縁の場所（入力の画素）と、縁の太さ
        lo, hi = q[:n // 12].mean(), q[-n // 12:].mean()
        at = np.flatnonzero(q > lo + (hi - lo) * .5)[0] / n * 6
        return at, (np.flatnonzero(q > lo + (hi - lo) * .9)[0] - np.flatnonzero(q > lo + (hi - lo) * .1)[0]) / n * 6
    (a, wide), (b, _) = step(row, 960), step(true, 120)
    plain = np.float32(cv2.resize(s[29:35, 44:50], (960, 960), interpolation=cv2.INTER_CUBIC)[480]).mean(1)
    assert abs(a - b) < .12 and wide < step(plain, 960)[1] * .5


@pytest.mark.slow
def test_two_colours_and_clear_parts_survive_the_way_in():
    line = np.full((96, 96, 3), 255, np.uint8)
    cv2.line(line, (10, 20), (80, 70), (0, 0, 0), 3)
    got, _ = crop(rgba(line), (40, 38, 8, 8), 50)
    assert got.shape == (400, 400, 4) and len(np.unique(got[..., :3].reshape(-1, 3), axis=0)) == 2
    a = np.zeros((128, 128, 4), np.uint8)
    cv2.circle(a, (64, 64), 40, (200, 60, 40, 255), -1, cv2.LINE_AA)
    rim, _ = crop(a, (20, 60, 8, 8), 64, method="kirei")
    assert rim[256, 4, 3] == 0 and rim[256, -4, 3] == 255 and np.ptp(np.int32(rim[256, -40:, :3]), 0).max() < 8


def test_a_size_nobody_can_open_is_refused():
    with pytest.raises(CropError):
        crop(rgba(small(cel(256), 2)), (0, 0, 100, 100), 400)
