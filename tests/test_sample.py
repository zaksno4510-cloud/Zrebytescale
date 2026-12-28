"""見本で描く（sample）：形の見本を渡して、数画素の物・ひどくぼけた物を描き直す。見本も写真も、ここで描いた物だけ（実在の物の形は使わない）。"""
import importlib.util
from pathlib import Path

import cv2
import numpy as np
import pytest

from zrebytescale import origin
from zrebytescale import sample as SM
from zrebytescale.auto import enlarge
from zrebytescale.cli import main
from zrebytescale.draw import picfile as PF

spec = importlib.util.spec_from_file_location("shapes", Path(__file__).resolve().parents[1] / "bench" / "shapes.py")
Q = importlib.util.module_from_spec(spec)
spec.loader.exec_module(Q)
ALL = [SM.shape_of(Q.shape(k), k) for k in Q.KINDS]


def rgba(a):
    return np.dstack([a, np.full(a.shape[:2], 255, np.uint8)])


def box_of(kind, turn, long, side, loose=1.12):
    """物がちょうど入るくらいの枠"""
    a, b = SM._reach(ALL[Q.KINDS.index(kind)], turn)
    w, h, c = int(round(a * long * loose)), int(round(b * long * loose)), (side - 1) / 2
    return int(round(c - w / 2 + .5)), int(round(c - h / 2 + .5)), w, h


def db(a, b):
    return float(10 * np.log10(255 ** 2 / np.mean((np.float32(a[..., :3]) - np.float32(b[..., :3])) ** 2)))


@pytest.mark.slow
@pytest.mark.parametrize("kind, turn, long, blur, side", [("jet", 34, 14, .5, 48), ("boat", 197, 10, .5, 48), ("delta", 301, 40, 3., 128)])
def test_what_it_is_and_which_way_it_points_come_out_of_a_few_pixels(kind, turn, long, blur, side):
    f, _ = Q.photo(kind, turn, long, blur, 2., side, 3, (.14, 250.))
    _, t = SM.find(f, ALL, box_of(kind, turn, long, side))
    assert t["sample"] == kind and t["sure"]
    assert abs((t["turn"] - turn + 180) % 360 - 180) < 4 and abs(t["size"] / long - 1) < .06
    assert np.hypot(t["at"][0] - (side - 1) / 2, t["at"][1] - (side - 1) / 2) < .04 * long


@pytest.mark.slow
def test_the_shadow_is_found_and_none_is_made_up():
    side, box = 64, box_of("prop", 20, 18, 64)
    seen = {}
    for name, sun in (("ある", (.16, 215.)), ("ない", None)):
        f, _ = Q.photo("prop", 20, 18, .5, 2., side, 7, sun)
        seen[name] = SM.find(f, ALL[1:2], box)[1]["shadow"]
    assert seen["ない"] is None
    assert abs(seen["ある"][0] - .16 * 18) < 1 and abs(seen["ある"][1] - 215) < 20


@pytest.mark.slow
def test_the_drawing_is_nearer_the_truth_than_enlarging_and_leaves_no_ghost():
    kind, turn, long, side, k = "jet", 118, 13, 48, 10
    f, T = Q.photo(kind, turn, long, .5, 2., side, 11, (.13, 300.), k)
    view = (12, 12, 24, 24)
    big, told = SM.redraw(rgba(f), ALL, [box_of(kind, turn, long, side)], k, view)
    v = T[120:360, 120:360]
    plain = enlarge(rgba(f), (side * k, side * k))[0][120:360, 120:360]
    assert big.shape == (240, 240, 4) and told[0]["sample"] == kind and (big[..., 3] == 255).all()
    assert db(big, v) > db(plain, v) + 1.5
    s, c = ALL[Q.KINDS.index(kind)], (24 * k - 1) / 2
    inside = SM._put(s, turn, long * k, c, c, 24 * k, only=True) > .95
    edge = np.abs(np.diff(np.float32(big[..., :3]).mean(2), axis=1)).max()
    assert db(big[inside], v[inside]) > db(plain[inside], v[inside]) + 2 and edge > 40                 # 色は合っていて、輪郭はくっきり


@pytest.mark.slow
def test_nothing_changes_far_from_the_box():
    f = rgba(Q.photo("car", 70, 16, .6, 2., 96, 5, (.12, 100.))[0])
    big, _ = SM.redraw(f, ALL[3:4], [box_of("car", 70, 16, 96)], 1.)
    diff = (big != f).any(2)
    ys, xs = np.nonzero(diff)
    assert big.shape == f.shape and diff[40:56, 40:56].any()
    assert min(ys.min(), xs.min()) > 25 and max(ys.max(), xs.max()) < 70


@pytest.mark.slow
def test_another_thing_than_the_samples_is_told():
    f, _ = Q.photo("car", 210, 24, .5, 2., 72, 8, None)
    _, t = SM.find(f, [ALL[0], ALL[4]], box_of("car", 210, 24, 72))
    assert not t["sure"] and t["rest"] > 3 * SM.OTHER


def test_a_sample_may_stand_on_one_plain_colour_but_not_on_a_scene():
    a = Q.shape("delta", 200)
    w = np.float32(a[..., 3:]) / 255
    flat = SM.shape_of(np.uint8(a[..., :3] * w + (0, 160, 70) * (1 - w)))
    clear = SM.shape_of(a)
    assert abs(flat.full.shape[0] - clear.full.shape[0]) <= 2 and abs(flat.full.shape[1] - clear.full.shape[1]) <= 2
    small = [cv2.resize(q.full[..., 3], (64, 64), interpolation=cv2.INTER_AREA) for q in (flat, clear)]
    assert np.abs(np.float32(small[0]) - small[1]).mean() < 6
    with pytest.raises(SM.SampleError, match="背景"):
        SM.shape_of(np.uint8(np.random.default_rng(0).integers(0, 255, (40, 60, 3))))
    with pytest.raises(SM.SampleError, match="形がありません"):
        SM.shape_of(np.zeros((30, 30, 4), np.uint8))


@pytest.mark.slow
def test_the_command_writes_the_part_and_says_it_was_drawn_from_a_sample(tmp_path, capsys):
    import PIL.Image as IM
    f, _ = Q.photo("prop", 300, 15, .5, 2., 60, 2, (.12, 60.))
    IM.fromarray(f).save(tmp_path / "空.png")
    for k in ("prop", "boat"):
        IM.fromarray(Q.shape(k, 160)).save(tmp_path / f"{k}.png")
    x, y, w, h = box_of("prop", 300, 15, 60)
    args = ["sample", str(tmp_path / "空.png"), "--box", f"{x},{y},{w},{h}", "--with", str(tmp_path / "boat.png"), str(tmp_path / "prop.png")]
    assert main([*args, "-o", str(tmp_path / "出.png"), "--view", "15,15,30,20", "--width", "360", "--method", "そのまま", "--map"]) == 0
    assert .1 < origin.shares_of(tmp_path / "出_由来.png")["教わって描いた"] < .6
    out = IM.open(tmp_path / "出.png")
    assert out.size == (360, 240) and out.text["Description"] == SM.NOTE
    assert "prop：" in capsys.readouterr().out
    before = (tmp_path / "空.png").read_bytes()
    assert main([*args, "-o", str(tmp_path / "空.png")]) == 2                                          # 元の絵は守る
    assert main([*args, "-o", str(tmp_path / "だめ.png"), "--size", "9", "9", "9"]) == 2               # 見本と数が合わない
    assert main([*args, "-o", str(tmp_path / "だめ.png"), "--scale", "2000"]) == 2
    assert (tmp_path / "空.png").read_bytes() == before and not (tmp_path / "だめ.png").exists()


@pytest.mark.parametrize("name", ["a.png", "a.jpg", "a.tif", "a.webp", "a.tga"])
def test_the_note_is_kept_in_every_kind_of_file(tmp_path, name):
    a = rgba(np.uint8(np.arange(48 * 48 * 3).reshape(48, 48, 3) % 251))
    PF.write(tmp_path / name, a, PF.Info(note=SM.NOTE))
    assert SM.NOTE.encode("utf-8") in (tmp_path / name).read_bytes()
    assert PF.read(tmp_path / name)[0].shape == a.shape


def test_a_file_that_cannot_hold_the_note_is_refused(tmp_path, capsys):
    a = rgba(np.full((8, 8, 3), 90, np.uint8))
    with pytest.raises(PF.PicFileError, match="説明を書き込めません"):
        PF.write(tmp_path / "a.bmp", a, PF.Info(note=SM.NOTE))
    PF.write(tmp_path / "a.png", a)
    assert main(["sample", str(tmp_path / "a.png"), "--box", "1,1,5,5", "--with", str(tmp_path / "a.png"), "-o", str(tmp_path / "b.bmp")]) == 2
    assert "png・tga・tif" in capsys.readouterr().out and not list(tmp_path.glob("*.bmp"))
