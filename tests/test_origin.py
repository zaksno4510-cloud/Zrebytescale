"""由来の地図：答えの分かる絵で、描き足した所が分かり、答えの絵を「違う」と言わないこと"""
import json
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import anime  # noqa: E402
import borrow  # noqa: E402

from zrebytescale import origin as O  # noqa: E402
from zrebytescale import retype  # noqa: E402
from zrebytescale.cli import main  # noqa: E402
from zrebytescale.draw import enlargefolder as E  # noqa: E402

N = 144


@lru_cache
def scene(kind="blur"):
    """(元の絵, その 2 倍の細かさの答え)"""
    big = np.asarray(anime.paint("kao", 1, N)[0])[..., :3]
    u, r = big.shape[0] // N, np.random.default_rng(3)
    a = cv2.GaussianBlur(np.float32(big), (0, 0), {"blur": 1.1, "deep": 1.8, "jpeg": .6, "clean": .01}[kind] * u)
    a = np.uint8(np.clip(np.rint(cv2.resize(a, (N, N), interpolation=cv2.INTER_AREA) + r.normal(0, 1, (N, N, 3))), 0, 255))
    if kind == "jpeg":
        a = cv2.imdecode(cv2.imencode(".jpg", a[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 80])[1], 1)[..., ::-1].copy()
    return a, cv2.resize(big, (2 * N, 2 * N), interpolation=cv2.INTER_AREA)


@pytest.mark.parametrize("kind", ("clean", "blur", "deep", "jpeg"))
def test_the_answer_is_not_called_different_and_what_is_painted_on_it_is(kind):
    pic, true = scene(kind)
    assert O.trace(pic, true).shares()["元の絵と違う"] < .01
    forged = true.copy()
    cv2.line(forged, (100, 90), (140, 104), (40, 30, 40), 2, cv2.LINE_AA)            # 描き足した線
    cv2.circle(forged, (150, 200), 12, (250, 120, 120), -1, cv2.LINE_AA)            # 塗り変えた色
    new = np.abs(np.int32(forged) - true).max(2) > 40
    k = O.trace(pic, forged).kinds
    assert (k[new] == 2).mean() > .95
    assert (k[cv2.dilate(np.uint8(new), np.ones((41, 41))) == 0] == 2).mean() < .01


@pytest.mark.slow
@pytest.mark.parametrize("method, k", (("kirei", 2), ("kirei", 1), ("kukkiri", 2)))
def test_what_is_called_guessed_is_where_the_answer_is_missed(method, k):
    pic, true = scene()
    t = np.float32(true if k == 2 else cv2.resize(true, (N, N), interpolation=cv2.INTER_AREA))
    big = E.one(np.dstack([pic, np.full((N, N), 255, np.uint8)]), k, method)[0]
    o = O.trace(pic, big)
    far = np.abs(np.float32(big[..., :3]) - t).max(2)
    sure, guess = far[o.kinds == 0], far[o.kinds == 1]
    assert min(len(sure), len(guess)) > .1 * far.size and guess.mean() > 2 * sure.mean()
    assert o.shares()["元の絵と違う"] < .05


def test_plain_enlargement_adds_nothing():
    pic, _ = scene()
    o = O.trace(pic, cv2.resize(pic, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC))
    assert o.shares()["元の絵の情報"] > .97 and o.kinds.shape == (3 * N, 3 * N)
    assert O.trace(pic, pic).shares()["元の絵の情報"] == 1


def test_a_piece_and_a_clear_picture():
    pic, true = scene()
    whole, part = O.trace(pic, true).kinds, O.trace(pic, true[80:240, 60:200], box=(30, 40, 70, 80)).kinds
    assert (whole[100:220, 80:180] == part[20:140, 20:120]).mean() > .97
    clear = np.dstack([true, np.full(true.shape[:2], 255, np.uint8)])
    clear[:, :60, 3] = 0
    small = cv2.resize(clear, (N, N), interpolation=cv2.INTER_AREA)
    o = O.trace(small, clear)
    assert not (o.kinds[:, :50]).any() and o.shares()["元の絵と違う"] < .01                 # 見えない所の色は、数えない
    clear[100:160, :40] = (0, 0, 0, 255)
    assert (O.trace(small, clear).kinds[104:156, 4:36] == 2).all()                       # 透明な所に描き足した物


def test_long_pictures_are_the_same_in_bands(monkeypatch):
    pic, true = scene()
    a = O.trace(pic, true).kinds
    monkeypatch.setattr(O, "BAND", 50)
    assert (O.trace(pic, true).kinds != a).mean() < .001


@pytest.fixture
def put(tmp_path):
    def go(name, a):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        Image.fromarray(a).save(tmp_path / name)
        return tmp_path / name
    return go


def test_crop_and_letter_write_it_beside(put, tmp_path, capsys):
    f, out = put("a.png", scene()[0]), tmp_path / "出" / "b.png"
    assert main(["crop", str(f), "-o", str(out), "--box", "30,40,70,80", "--scale", "3", "--method", "kirei", "--map"]) == 0
    at = tmp_path / "出" / "b_由来.png"
    with Image.open(at) as im:
        assert im.mode == "P" and im.size == (210, 240) and set(np.unique(im)) <= {0, 1, 2}
    got = O.shares_of(at)
    assert got and got["推定で補った"] > .05 and "推定で補った" in capsys.readouterr().out and O.shares_of(out) is None
    was = put("b_由来.png", scene()[0])
    before = was.read_bytes()
    assert main(["crop", str(was), "-o", str(tmp_path / "b.png"), "--box", "30,40,70,80", "--map"]) == 2 and was.read_bytes() == before
    line = np.full((60, 120, 3), 250, np.uint8)
    font = retype.fonts_in(None)[0]
    cv2.putText(line, "HELLO", (12, 38), cv2.FONT_HERSHEY_SIMPLEX, .8, (20, 20, 30), 2, cv2.LINE_AA)
    line = cv2.GaussianBlur(line, (0, 0), 1.)
    g = put("字.png", line)
    assert main(["letter", str(g), "-o", str(out), "--box", "8,14,96,32", "--text", "HELLO", "--font", str(font[0]), "--map"]) == 0, capsys.readouterr().out
    with Image.open(at) as im:
        k = np.asarray(im)
    assert .02 < (k == 4).mean() < .6 and not k[:8].any()


def test_the_folder_keeps_and_renews_it(put, tmp_path):
    a, b = scene()[0], scene("clean")[0]
    put("絵/甲.png", a), put("絵/乙.png", b)
    src, out = tmp_path / "絵", tmp_path / "大"
    run = lambda **k: E.run([src], out, method="auto", say=lambda *_: None, **k)         # noqa: E731
    run()
    assert not (out / "由来").exists()
    was = (out / "甲.png").stat().st_mtime_ns
    got = run(maps=True)                                                                 # できている絵は描き直さず、地図だけを足す
    assert all(r["kept"] and r["origin"] for r in got["rows"]) and (out / "甲.png").stat().st_mtime_ns == was
    at = out / "由来" / "甲.png"
    assert O.shares_of(at) == json.loads((out / E.RECORD).read_text(encoding="utf-8"))["pictures"]["甲.png"]["origin"]
    made = at.stat().st_mtime_ns
    run(maps=True)
    assert at.stat().st_mtime_ns == made
    rec = json.loads((out / E.RECORD).read_text(encoding="utf-8"))
    rec["pictures"]["甲.png"].pop("edition")                                               # 前の版が書いた地図は、作り直す
    (out / E.RECORD).write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    assert all(r["kept"] for r in run(maps=True)["rows"]) and at.stat().st_mtime_ns != made
    put("絵/甲.png", a[::-1].copy())
    got = run()
    assert not at.exists() and (out / "由来" / "乙.png").exists()                           # 作り直した絵の、古い地図は残さない
    put("絵/由来/丙.png", a)
    with pytest.raises(E.FolderError, match="由来"):
        run(maps=True)


@pytest.mark.slow
def test_borrowed_places_are_told_apart():
    pic, clear, *_, k = borrow.pair("同じ絵", 1, N)
    a, b = (np.dstack([q, np.full(q.shape[:2], 255, np.uint8)]) for q in (pic, clear))
    big, told = E.one(a, k, "kirei", clear=[b])
    got = O.trace(a, big, clear=[b]).shares()
    assert told["borrowed"] > .1 and abs(got["借りた"] - told["borrowed"]) < .15 and got["元の絵と違う"] < .05
    assert O.trace(a, big).shares()["借りた"] == 0


def test_a_piece_is_compared_with_what_lies_around_it():
    """切り抜きの端のそばには、外の物もぼけて混ざっている"""
    pic, true = scene("deep")
    for x, y, w, h in ((30, 40, 70, 80), (0, 20, 60, 60), (80, 90, 64, 54)):
        assert O.trace(pic, true[2 * y:2 * (y + h), 2 * x:2 * (x + w)], box=(x, y, w, h)).shares()["元の絵と違う"] < .02


@pytest.mark.parametrize("k", (1, 1.5, 2, 5))
def test_what_was_wrongly_painted_is_undone_and_the_rest_stays(k):
    pic, true = scene()
    size = (int(N * k),) * 2
    good = cv2.resize(true, size, interpolation=cv2.INTER_AREA if k <= 2 else cv2.INTER_CUBIC)
    bad = good.copy()
    cv2.line(bad, tuple(int(q * k) for q in (50, 45)), tuple(int(q * k) for q in (70, 52)), (40, 30, 40), max(int(k), 1), cv2.LINE_AA)
    cv2.circle(bad, tuple(int(q * k) for q in (75, 100)), int(6 * k), (90, 120, 250), -1, cv2.LINE_AA)
    on = np.abs(np.int32(bad) - good).max(2) > 40
    for a, b in ((bad, good), (np.dstack([bad, np.full(size, 255, np.uint8)]), good)):
        got, share = O.mend(pic, a)
        far = np.abs(np.float32(got[..., :3]) - b).max(2)
        ring = (cv2.dilate(np.uint8(on), np.ones((61, 61))) > 0) & ~on
        assert far[ring].mean() < 6                                                        # まわりに、にじみも、縁の跡も出さない
        assert far[on].mean() < .2 * np.abs(np.float32(bad) - b).max(2)[on].mean() and 0 < share < .2
        assert got.shape == a.shape and (far[cv2.dilate(np.uint8(on), np.ones((61, 61))) == 0] < 2).mean() > .97
    assert (bad == cv2.resize(bad, size)).all() and O.trace(pic, got).shares()["元の絵と違う"] < .02


def test_a_good_picture_is_returned_as_it_is():
    pic, true = scene()
    plain = cv2.resize(pic, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    got, share = O.mend(pic, plain)
    assert got is plain and share == 0


@pytest.mark.slow
def test_the_folder_and_the_crop_mend_when_asked(put, tmp_path, capsys):
    """指定した時だけ直し、2 度目は作り直さない"""
    a = scene("deep")[0]
    for n in range(3):
        put(f"絵/a_{n}.png", np.roll(a, n, 1))
    put("一枚/b.png", a)
    far = {}
    for fit in (False, True):
        for name in ("絵", "一枚"):
            got = E.run([tmp_path / name], tmp_path / f"{name}{fit}", method="kirei", say=lambda *_: None, fit=fit, maps=True)
            far[name, fit] = [r["origin"]["元の絵と違う"] for r in got["rows"]]
            assert all(("fitted" in r) == fit for r in got["rows"])
            assert all(r["kept"] for r in E.run([tmp_path / name], tmp_path / f"{name}{fit}", method="kirei", say=lambda *_: None, fit=fit)["rows"])
    assert far["一枚", True][0] <= far["一枚", False][0] and far["一枚", True][0] < .001
    assert all(q < p + .005 for p, q in zip(far["絵", False], far["絵", True]))              # 連番では、前のコマから引き継いだ所は、そのまま
    args = ["crop", str(tmp_path / "一枚" / "b.png"), "--box", "30,20,80,60", "--scale", "2", "--method", "kirei"]
    assert main([*args, "-o", str(tmp_path / "c.png"), "--fit"]) == 0 and "元の絵に合わせて直した所" in capsys.readouterr().out


def test_see_through_edges_and_few_colours_are_left_alone():
    pic = np.zeros((90, 90, 4), np.uint8)
    cv2.circle(pic, (45, 45), 30, (200, 120, 90, 255), -1)
    big, told = E.one(pic, 2, "kirei", fit=True)
    assert told["way"] == "色数のまま" and "fitted" not in told and np.array_equal(big, E.one(pic, 2, "kirei")[0])
    soft = cv2.GaussianBlur(np.float32(pic), (0, 0), 1.2)
    soft = np.dstack([np.full((90, 90, 3), (200, 120, 90)), soft[..., 3]]).astype(np.uint8)
    big = cv2.resize(soft, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    bad = big.copy()
    bad[84:96, 84:96, :3] = 20                                                            # まん中と、透けたふち
    bad[28:34, 84:96, :3] = 20
    got = O.mend(soft, bad)[0]
    assert np.array_equal(got[..., 3], bad[..., 3]) and np.abs(np.int32(got[86:94, 86:94, :3]) - big[86:94, 86:94, :3]).mean() < 40
    assert np.array_equal(got[28:34, 84:96], bad[28:34, 84:96])
