"""手ぶれ：絵だけから道のりを読んで戻せること、ぶれていない絵・一部だけが動いた絵には手を付けないこと"""
import json
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import compare  # noqa: E402
import hard  # noqa: E402
import shake as B  # noqa: E402

from zrebytescale import shake as K  # noqa: E402
from zrebytescale.cli import main  # noqa: E402
from zrebytescale.draw import enlargefolder as E  # noqa: E402


def near(a, t) -> float:
    """縁の所での、答えとの近さ（PSNR。まわりの 8 px は見ない）"""
    a, t = (np.float32(compare.u8(v))[8:-8, 8:-8] for v in (a, t))
    return float(10 * np.log10(255 ** 2 / ((a - t) ** 2)[compare.edges(t)].mean()))


@lru_cache
def scene(name, kind):
    """(ぶれた絵, ぶれの無い絵, 本当の道のり)"""
    big = compare.drawn(name, 3)
    return *B.shaken(big, kind, 3)[:1], compare.u8(hard.shrink(big, B.U)), B.shaken(big, kind, 3)[1]


@pytest.mark.slow
@pytest.mark.parametrize("name, kind", (("kao", "l9"), ("kao", "c8")))
def test_the_path_is_read_from_the_picture_alone_and_undone(name, kind):
    pic, true, path = scene(name, kind)
    got, long = K.read(pic), B.KINDS[kind][0]
    assert abs(got.length - long) < .08 * long
    off = abs(got.angle - K.Shake(path[::6], K.TIP, 0).angle)
    assert min(off, 180 - off) < 6
    edge = [near(a, true) for a in (pic, K.steady(pic, got), K.steady(pic, K.Shake(path[::6], K.TIP, 0)))]
    assert edge[1] > edge[0] + 5 and edge[1] > edge[2] - 2                          # 本当の道のりを知っている時に、近い


@lru_cache
def photo():
    """(カメラが回りながら撮った写真, ぶれの無い写真, 本当の動き)"""
    big = B.drawn("sheet", 3, ("iro",) * 4)                                               # 字の絵は、書体の無い機械では描けない
    big = big[160 * 8:800 * 8, 160 * 8:800 * 8]
    pic, move = B.turned(big, 3, roll=10)
    return pic, compare.u8(hard.shrink(big, B.U)), K.Shake(move, K.TIP, 0, True, pic.shape[:2])


@pytest.mark.slow
def test_a_photo_shaken_differently_at_every_place_is_read_as_one_movement():
    pic, true, real = photo()
    got = K.read(pic)
    assert got.light and abs(got.length - real.length) < .25 * real.length
    places = [(x, y) for x in (128, 512) for y in (128, 512)]
    a, b, c = (np.stack([K.spread(p, 1., 20) for p in s.at(places)]) for s in (got, real, K.replace(real, move=real.path)))
    like, same = ((q * b).sum((1, 2)) / np.sqrt((q * q).sum((1, 2)) * (b * b).sum((1, 2))) for q in (a, c))
    assert like.min() > .9 and same.max() < .9                                       # 隅ごとに違う広がりを、真ん中の道のりをどこにでも当てはめるより、よく言い当てる
    assert near(K.steady(pic, got), true) > near(pic, true) + 3
    q = got.dict()
    assert q["least"] < q["length"] < q["most"] and f"（場所により {q['least']}〜{q['most']}）" in K.told(q)


def test_a_known_movement_is_undone_place_by_place_at_any_size():
    pic, true, real = photo()
    before = near(pic, true)
    assert near(K.steady(pic, real), true) > before + 3
    wrong = K.replace(real, move=real.move * [1, 1, -1, -1, -1, -1])
    assert near(K.steady(pic, real), true) > near(K.steady(pic, wrong), true) + 1.5                       # 場所による違いが効いている
    big = np.repeat(np.repeat(pic, 2, 0), 2, 1)                                     # 読む大きさより大きい写真
    half = K.cv2.resize(K.steady(big, K.replace(real.scaled(2), shape=big.shape[:2])), None, fx=.5, fy=.5, interpolation=K.cv2.INTER_AREA)
    assert near(half, true) > before + 2.5


@pytest.mark.slow
def test_a_photo_that_is_only_blurred_is_not_called_shaken():
    for lit in (False, True):
        got = K._camera(np.float32(K.cv2.GaussianBlur(photo()[1], (0, 0), 2)), lit=lit)
        assert got.length < 1 or not got.sure


@pytest.mark.parametrize("name, kind", (("kao", "no"), ("kao", "g12"), ("moyo", "no")))
def test_a_picture_that_is_not_shaken_is_left_alone(name, kind):
    pic = scene(name, kind)[0]
    out, told = K.unshaken(pic)
    assert out is pic and told == {"shake": None}


@pytest.mark.slow
def test_a_picture_in_which_only_a_part_moved_is_left_alone():
    (moved, _, _), pic = scene("kao", "l9"), scene("kao", "no")[0].copy()
    pic[60:150, 60:150] = moved[60:150, 60:150]
    assert K.read(pic) is None


def test_a_movement_must_have_erased_what_it_erases():
    pic, sharp, path = scene("iro", "l9")
    move = K.Shake(path[::6], K.TIP, 0)
    assert K._lost(np.float32(pic), move) < K.LOST - .5
    cloth = compare.u8(hard.shrink(compare.drawn("nuno", 104), B.U))                 # 繰り返しの模様は、手ぶれと読み違えやすい
    for a in (sharp, cloth):
        assert K._lost(np.float32(a), move) > K.LOST + .2


@pytest.mark.slow
def test_sharp_cloth_is_not_called_shaken():
    assert K.read(B.shaken(compare.drawn("nuno", 104), "no", 104)[0]) is None


def test_cels_and_cutouts_are_not_looked_at(monkeypatch):
    monkeypatch.setattr(K, "read", lambda *_: pytest.fail("見ている"))
    a = np.dstack([scene("kao", "l9")[0], np.full((240, 240), 255, np.uint8)])
    assert K.unshaken(a, hard=True)[0] is a
    a = a.copy()
    a[0, 0, 3] = 0
    assert K.unshaken(a)[0] is a


def test_large_pictures_are_undone_in_cells_without_seams(monkeypatch):
    pic = np.float32(scene("kao", "l9")[0])
    shake = K.Shake(scene("kao", "l9")[2][::6], K.TIP, 0)
    whole = K.steady(pic, shake, 1.5)
    assert whole.dtype == np.float32 and whole.shape == pic.shape
    monkeypatch.setattr(K, "CELL", 120)
    parts = K.steady(pic, shake, 1.5)
    step = [np.abs(np.diff(a, axis=n))[(slice(20, -20), 119) if n else (119, slice(20, -20))].mean() for a in (whole, parts) for n in (0, 1)]
    assert step[2] < 1.15 * step[0] and step[3] < 1.15 * step[1]
    true = scene("kao", "l9")[1]
    assert near(parts, true) > near(whole, true) - .5


def test_the_folder_undoes_it_when_asked_and_keeps_the_original(tmp_path, monkeypatch, capsys):
    """読む所は上で確かめたので、ここでは、読んだ後の流れだけを見る"""
    pic, true, path = scene("kao", "l9")
    seen = K.Shake(path[::6], K.TIP, .1)
    monkeypatch.setattr(K, "read", lambda p: seen if np.array_equal(p[..., :3], pic) else None)
    (tmp_path / "in").mkdir()
    Image.fromarray(pic).save(tmp_path / "in/a.png")
    Image.fromarray(scene("kao", "no")[0]).save(tmp_path / "in/b.png")
    was = [(f, f.read_bytes()) for f in sorted((tmp_path / "in").iterdir())]
    got = {n: E.run([tmp_path / "in"], tmp_path / str(n), scale=None, height=240, method="kirei", say=lambda *_: None, unshake=n, maps=True) for n in (False, True)}
    a, b = got[True]["rows"]
    assert a["shake"]["length"] == 9 and "origin" not in a and b["shake"] is None and "origin" in b
    assert (tmp_path / "True/b.png").read_bytes() == (tmp_path / "False/b.png").read_bytes()
    assert "unshake" not in json.loads((tmp_path / "False" / E.RECORD).read_text("utf-8"))["settings"]
    edge = [near(np.asarray(Image.open(tmp_path / f"{n}/a.png").convert("RGB")), true) for n in (False, True)]
    assert edge[1] > edge[0] + 4
    assert all(f.read_bytes() == q for f, q in was)                                 # 元の絵は、そのまま
    assert [r["kept"] for r in E.run([tmp_path / "in"], tmp_path / "True", scale=None, height=240, method="kirei", say=lambda *_: None, unshake=True, maps=True)["rows"]] == [True, True]
    assert main(["crop", str(tmp_path / "in/a.png"), "-o", str(tmp_path / "c.png"), "--box", "60,60,80,80", "--scale", "2", "--unshake", "--map"]) == 0
    assert "手ぶれを戻した：長さ 9.0 px" in capsys.readouterr().out and not (tmp_path / "c_由来.png").exists()
    c = np.asarray(Image.open(tmp_path / "c.png").convert("RGB").resize((80, 80), Image.Resampling.BOX))
    assert near(c, true[60:140, 60:140]) > near(pic[60:140, 60:140], true[60:140, 60:140]) + 3


@pytest.mark.parametrize("light, end", ((False, ",絵"), (True, "")))
def test_a_short_shake_is_undone_when_the_length_and_angle_are_given(light, end):
    big = compare.drawn("kao", 3)
    pic, true = B.short(big, 4, light, 1), compare.u8(hard.shrink(big, B.U))
    out, told = K.unshaken(pic, hand="4,35" + end)
    assert told["shake"]["hand"] and told["shake"]["length"] == 4 and told["shake"]["angle"] == 35 and "決めた通りに" in K.told(told["shake"])
    assert near(out, true) > near(pic, true) + 1
    assert np.abs(np.int16(K.unshaken(pic, hand="4,215" + end)[0]) - out).max() <= 1                            # 逆向きは、同じぶれ
    assert near(K.unshaken(pic, hand="5,45" + end)[0], true) > near(pic, true)                                # 少しずれても、悪くならない


def test_a_short_shake_in_a_large_photo_is_not_shrunk_away():
    assert K.shrunk(K.by_hand("5,0", (3000, 4000)), 3000, 4000) == 1
    assert K.shrunk(K.by_hand("16,0", (3000, 4000)), 3000, 4000) == 2
    assert K.shrunk(K.by_hand("90,0", (3000, 4000)), 3000, 4000) == 4


@pytest.mark.parametrize("bad", ("", "5", "x,3", "0,3", "101,3", "5,nan", "5,3,0", "5,3,9", "5,3,2,1", "5,3,油絵", "絵"))
def test_a_length_and_angle_that_make_no_sense_are_refused(bad):
    with pytest.raises(K.HandError, match="長さ,向き"):
        K.by_hand(bad, (10, 10))


def test_the_commands_take_the_length_and_angle(tmp_path, capsys):
    (tmp_path / "in").mkdir()
    a = compare.u8(cv2.GaussianBlur(np.float32(np.random.default_rng(0).integers(0, 2, (12, 12, 3)).repeat(8, 0).repeat(8, 1) * 200 + 20), (0, 0), 1))
    Image.fromarray(a).save(tmp_path / "in/a.png")
    Image.fromarray(np.dstack([a, np.full((96, 96), 90, np.uint8)])).save(tmp_path / "in/b.png")
    run = ["folder", str(tmp_path / "in"), "-o", str(tmp_path / "out"), "--same-size", "--method", "kirei"]
    assert main([*run, "--shake", "4,30"]) == 0
    text = capsys.readouterr().out
    assert "決めた通りに戻した：長さ 4.0 px・向き 30" in text and "透明な所のある絵の手ぶれは、戻せません" in text
    assert json.loads((tmp_path / "out" / E.RECORD).read_text("utf-8"))["settings"]["unshake"] == "4,30"
    one = (tmp_path / "out/a.png").read_bytes()
    assert main([*run, "--shake", "4,120"]) == 0 and (tmp_path / "out/a.png").read_bytes() != one                # 設定が変われば、作り直す
    capsys.readouterr()
    crop = ["crop", str(tmp_path / "in/a.png"), "-o", str(tmp_path / "c.png"), "--box", "10,10,50,50", "--scale", "1"]
    assert main([*crop, "--shake", "4,30"]) == 0 and "決めた通りに" in capsys.readouterr().out
    for bad in ([*run, "--shake", "4"], [*crop, "--shake", "500,1"]):
        assert main(bad) == 2 and "長さ,向き" in "".join(capsys.readouterr())
    for both in (run, crop):
        with pytest.raises(SystemExit):
            main([*both, "--unshake", "--shake", "4,30"])


def test_numbered_pictures_are_undone_too(tmp_path, monkeypatch):
    pic, _, path = scene("kao", "l9")
    monkeypatch.setattr(K, "read", lambda p: K.Shake(path[::6], K.TIP, .1))
    (tmp_path / "in").mkdir()
    for n in range(3):
        Image.fromarray(np.roll(pic, 3 * n, 1)).save(tmp_path / f"in/c_{n:03d}.png")
    got = E.run([tmp_path / "in"], tmp_path / "out", scale=None, height=240, method="kirei", say=lambda *_: None, unshake=True)
    assert not got["failed"] and all(r["shake"]["length"] == 9 and "cut" in r for r in got["rows"])
