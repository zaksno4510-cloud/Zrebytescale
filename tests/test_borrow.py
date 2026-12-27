"""はっきりした絵から、消えた細部を借りる（borrow）。素材は、bench/borrow.py で描いた物だけ。"""
import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from zrebytescale import borrow as B
from zrebytescale import film as F
from zrebytescale import kirei as KR
from zrebytescale import kukkiri as KK
from zrebytescale.cli import main
from zrebytescale.crop import crop
from zrebytescale.draw import enlargefolder as EF
from zrebytescale.draw import picfile as PF
from zrebytescale.draw.enlargefolder import FolderError, one

spec = importlib.util.spec_from_file_location("bench_borrow", Path(__file__).resolve().parents[1] / "bench" / "borrow.py")
bench = sys.modules["bench_borrow"] = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)
near, rgba = bench.near, bench.rgba
SIDE = 128


@pytest.fixture(scope="module")
def eye():
    """片目を閉じた絵：(ぼけた絵, はっきりした絵（両目が開いている）, 答え, 変わった所, きれい, 借りた, したこと)"""
    small, own, answer, gone, k = bench.pair("目を閉じた", side=SIDE)
    big, told = one(rgba(small), k, "kirei", clear=[own])
    return small, own, answer, gone, one(rgba(small), k, "kirei")[0], big, told


def write(path, a):
    path.parent.mkdir(parents=True, exist_ok=True)
    PF.write(path, a if a.shape[2] == 4 else rgba(np.uint8(np.clip(np.rint(a), 0, 255))))
    return path


@pytest.mark.slow
def test_lost_details_come_back_and_changed_parts_stay(eye):
    small, own, answer, gone, plain, big, told = eye
    assert big.shape == plain.shape and told["borrowed"] > .7
    assert near(big[..., :3], answer) > near(plain[..., :3], answer) + 5
    assert near(big[..., :3], answer, ~gone) > near(plain[..., :3], answer, ~gone) + 6
    assert near(big[..., :3], answer, gone) > near(plain[..., :3], answer, gone) - .3                # 閉じた目に、開いた目を貼らない


@pytest.mark.slow
@pytest.mark.parametrize("name, more, share", [("夕方の光", 8, .8), ("ひどいぼけ", 7, .9), ("人物が動いた", 1.5, .5)])
def test_other_light_heavy_blur_and_a_figure_that_moves(name, more, share):
    small, own, answer, _, k = bench.pair(name, side=200)
    way = KR.decide(rgba(small))
    found = B.find(small, [own], way.dirt)
    plain = KR.enlarge(rgba(small), answer.shape[1::-1], way=way)[0]
    big = B.lend(plain, found)
    assert found.share > share and found.match > .5 and abs(found.blur - bench.CASES[name].blur) < .25
    assert near(big[..., :3], answer) > near(plain[..., :3], answer) + more
    assert len({s.own.name for s in found.sheets}) == 1 and len(found.sheets) >= 1


@pytest.mark.slow
def test_another_picture_is_refused():
    small, own, _, _, k = bench.pair("別の絵", side=SIDE)
    big, told = one(rgba(small), 2, "auto", clear=[own])
    assert told["borrowed"] == 0 and np.array_equal(big, one(rgba(small), 2, "auto")[0])
    small, _, answer, _, k = bench.pair("同じ絵", 1, SIDE)                       # 髪と色だけが違う、同じ形の顔：本当に同じ所だけを借りるので、悪くならない
    big, plain = (one(rgba(small), k, "layers", clear=q)[0][..., :3] for q in ([bench.pair("同じ絵", 2, SIDE)[1]], None))
    assert near(big, answer) > near(plain, answer) - .1


@pytest.mark.slow
def test_every_method_borrows_and_a_coarse_picture_is_made_finer_first():
    small, own, answer, _, k = bench.pair("回して寄せた", side=SIDE)
    size, truth = (2 * SIDE, 2 * SIDE), cv2.resize(answer, (2 * SIDE, 2 * SIDE), interpolation=cv2.INTER_AREA)
    for method in ("auto", "kukkiri"):
        big, told = one(rgba(small), 2, method, clear=[own])
        assert told["borrowed"] > .9 and near(big[..., :3], truth) > 26, method
    coarse = np.uint8(np.rint(cv2.resize(np.float32(own), (SIDE, SIDE), interpolation=cv2.INTER_AREA)))              # ぼけた絵と同じ画素数の、はっきりした絵
    found = B.find(small, [coarse])
    plain = cv2.resize(rgba(small), size, interpolation=cv2.INTER_CUBIC)
    seen = []

    def bigger(a, n):
        seen.append((a.shape, n))
        return KR.enlarge(a, (a.shape[1] * n, a.shape[0] * n))[0]
    fine, rough = (near(B.lend(plain, found, q)[..., :3], truth) for q in (bigger, None))
    assert fine > rough + .5 and seen == [((SIDE, SIDE, 4), 2)]
    B.lend(plain, found, bigger)
    assert len(seen) == 1                                                        # 大きくした絵は、とっておく


@pytest.mark.slow
def test_only_a_part_of_the_picture():
    small, own, answer, _, k = bench.pair("同じ絵", side=SIDE)
    box = (40, 48, 104, 112)
    whole = B.find(small, [own])
    part = B.find(small, [own], box=box)
    assert part.size == (64, 64) and part.share > .85 and abs(part.blur - whole.blur) < .15
    blank = np.full((192, 192, 4), 255, np.uint8)
    a, b = B.lend(blank, whole.within(box)), B.lend(blank, part)
    truth = answer[3 * 48:3 * 112, 3 * 40:3 * 104]
    assert near(a[..., :3], truth) > 25 and near(b[..., :3], truth) > 25
    assert whole.within(box).within((8, 8, 24, 24)).box == (48, 56, 64, 72)
    big, told = crop(rgba(small), (48, 52, 40, 36), 3, method="kirei", clear=[own])
    truth, plain = answer[3 * 52:3 * 88, 3 * 48:3 * 88], crop(rgba(small), (48, 52, 40, 36), 3, method="kirei")[0]
    assert big.shape == (108, 120, 4) and told["borrowed"] > .8 and near(big[..., :3], truth) > near(plain[..., :3], truth) + 4


@pytest.mark.slow
def test_clear_parts_of_a_cel_are_neither_lent_nor_changed():
    small, own, answer, _, k = bench.pair("同じ絵", side=SIDE)
    y, x = np.mgrid[:SIDE, :SIDE]
    inside = lambda n: np.uint8(255 * (np.hypot(cv2.resize(np.float32(x), (n, n)) - 64, cv2.resize(np.float32(y), (n, n)) - 70) < 50))      # noqa: E731
    cel, clear = rgba(small), rgba(own)
    cel[..., 3], clear[..., 3] = inside(SIDE), inside(own.shape[0])
    big, told = one(cel, 3, "layers", clear=[clear])
    plain = one(cel, 3, "layers")[0]
    assert np.array_equal(big[..., 3], plain[..., 3]) and told["borrowed"] > .2                      # 透明さは、自分で直した物のまま
    deep = cv2.erode(np.uint8(plain[..., 3] == 255), np.ones((31, 31), np.uint8)) > 0
    assert near(big[..., :3], answer, deep) > near(plain[..., :3], answer, deep) + 5
    assert sum(s.sure for s in B.find(cel, [clear]).sheets)[cel[..., 3] < 255].max() < .1            # ふちの半透明な所は借りない（ならした、ごくわずかなすそだけ）


@pytest.mark.slow
def test_the_measured_blur_is_used_only_when_it_can_be_trusted():
    small, own, *_ = bench.pair("同じ絵", side=SIDE)
    found, way = B.find(small, [own]), KR.decide(rgba(small))
    clear = KK.Way(**vars(way), much=.5)
    assert abs(found.blur - 1) < .1 and B.surer(way, found).dirt.blur == found.blur == B.surer(clear, found).dirt.blur and B.surer(clear, found).much == .5
    for w, f in ((replace(way, stretched=2.), found), (replace(way, dirt=replace(way.dirt, paired=1.)), found), (way, replace(found, blur=.1)), (way, replace(found, match=.1)), (None, found)):
        assert B.surer(w, f) is w


@pytest.mark.slow
def test_the_most_alike_of_many_pictures_is_tried_first():
    small, own, *_ = bench.pair("同じ絵", side=64)
    r = np.random.default_rng(0)
    many = [B.own_of(np.uint8(np.clip(r.normal(c, 20, (64, 64, 3)), 0, 255)), f"{i}") for i, c in enumerate(r.integers(0, 255, (9, 3)))]
    many.insert(5, B.own_of(own, "これ"))
    got = B.alike([small], many)
    assert got[0].name == "これ" and len(got) == B.TRIED and B.fitting([np.float32(rgba(small))], many, 1.) == [many[5]]


@pytest.mark.slow
def test_a_film_borrows_without_flicker():
    """口だけが動く連番：止まっている所は 1 画素も変わらず、動いた口は、前の絵のままにならない"""
    small, own, answer, _, k = bench.pair("同じ絵", side=SIDE)
    r, row, truth = np.random.default_rng(0), [], []
    for i in range(6):
        big = np.uint8(cv2.resize(own, (4 * SIDE, 4 * SIDE), interpolation=cv2.INTER_CUBIC))
        if i >= 3:                                                               # 口が開く
            cv2.ellipse(big, (int(.5 * 4 * SIDE), int(.8 * 4 * SIDE)), (30, 18), 0, 0, 360, (150, 40, 60), -1, cv2.LINE_AA)
        truth.append(cv2.resize(np.float32(big), (2 * SIDE, 2 * SIDE), interpolation=cv2.INTER_AREA))
        f = cv2.resize(cv2.GaussianBlur(np.float32(big), (0, 0), 4.), (SIDE, SIDE), interpolation=cv2.INTER_AREA)
        row.append(np.uint8(np.clip(np.rint(f + r.normal(0, .8, f.shape)), 0, 255)))
    got = [(big, told) for big, told in F.enlarge(row, 2, "kirei", jobs=2, clear=[own])]
    plain = [big for big, _ in F.enlarge(row, 2, "kirei", jobs=2)]
    assert len(got) == 6 and got[1][0] is got[0][0] and got[0][1]["borrowed"] > .9
    mouth = np.zeros((2 * SIDE, 2 * SIDE), bool)
    mouth[int(1.5 * SIDE):int(1.7 * SIDE), int(.85 * SIDE):int(1.15 * SIDE)] = True
    for i in (0, 5):
        assert near(got[i][0][..., :3], truth[i]) > near(plain[i][..., :3], truth[i]) + 4
        assert near(got[i][0][..., :3], truth[i], mouth) > near(plain[i][..., :3], truth[i], mouth) - .5
    still = ~cv2.dilate(np.uint8(mouth), np.ones((97, 97), np.uint8)).astype(bool)
    assert np.array_equal(got[0][0][still], got[5][0][still])


@pytest.mark.slow
def test_the_folder_command_and_its_record(tmp_path, capsys):
    small, own, answer, _, k = bench.pair("同じ絵", side=96)
    write(tmp_path / "in" / "a.png", small), write(tmp_path / "in" / "b.png", bench.pair("人物が動いた", side=96)[0])
    clear = write(tmp_path / "own" / "清書.png", own)
    ask = ["folder", str(tmp_path / "in"), "-o", str(tmp_path / "out"), "--method", "layers", "--scale", "3", "--jobs", "1", "--from", str(tmp_path / "own")]
    assert main(ask) == 0
    said = capsys.readouterr().out
    assert "はっきりした絵から借りた絵 1 枚" in said and "借りなかった絵：b.png" in said and "借りた所" in said
    made = json.loads((tmp_path / "out" / EF.RECORD).read_text(encoding="utf-8"))["pictures"]
    assert made["a.png"]["borrowed"] > .9 and made["b.png"]["borrowed"] == 0
    assert near(PF.read(tmp_path / "out" / "a.png")[0][..., :3], answer) > 25
    assert main(ask) == 0 and "前にできていた 2 枚" in capsys.readouterr().out                       # 同じはっきりした絵なら、作り直さない
    write(clear, own[:, ::-1])
    assert main(ask) == 0 and "前にできていた" not in capsys.readouterr().out                       # 差しかえたら、作り直す
    ask[ask.index("--from") + 1] = str(tmp_path / "無い絵.png")
    assert main(ask) == 2 and "ありません" in capsys.readouterr().out
    assert main(["crop", str(tmp_path / "in" / "a.png"), "-o", str(tmp_path / "c.png"), "--box", "30,30,40,30", "--from", str(clear)]) == 0
    assert "はっきりした絵" in capsys.readouterr().out
    with pytest.raises(FolderError):
        EF.run([tmp_path / "in"], tmp_path / "out2", clear=[tmp_path / "in" / "c.png"], say=lambda *_: None)


def test_pictures_are_read_once_and_again_when_they_change(tmp_path):
    f = write(tmp_path / "a.png", np.full((40, 40, 3), 90, np.uint8))
    a = B.owns([f])[0]
    assert B.owns([str(f)])[0] is a and a.name == "a.png" and a.a is None
    write(f, np.zeros((50, 40, 4), np.uint8))
    b = B.owns([f])[0]
    assert b is not a and b.rgb.shape == (50, 40, 3) and not b.a.any()
    c = B.own_of(np.uint8(np.random.default_rng(0).integers(0, 255, (60, 60, 3))))
    assert c.calmed(1.) is c.rgb and c.calmed(3.).std() < c.rgb.std() / 2 and c.calmed(3.) is c.calmed(3.)
