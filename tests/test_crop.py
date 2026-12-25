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
    for bad in ("1,2,3", "a,b,c,d", "0,0,4,40", "180,0,30,30", "-1,0,30,30", "nan,0,30,30", "inf,0,30,30"):
        with pytest.raises(CropError):
            box_of(bad, (200, 100))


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
