"""重ね（stack.py・shift.py・frames.py）と、位置合わせのクセ"""
import cv2
import numpy as np
import pytest

from zrebytescale import frames as FR
from zrebytescale import shift as SH
from zrebytescale import stack as SK
from zrebytescale.cli import main
from zrebytescale.measure import align as AL

MOVES = [(0, 0), (.5, .25), (-.75, .5), (.25, -.5), (1.25, .75), (-.5, -1.25)]


def big(n=96, k=4):
    """n*k の細かい絵：細い線・丸・文字・なだらかな色"""
    s = n * k
    y, x = np.mgrid[0:s, 0:s] / s
    a = np.dstack([200 + 40 * x, 190 + 30 * y, 170 + 0 * x]).astype(np.uint8)
    for i in range(9):
        cv2.line(a, (int(s * (.1 + .05 * i)), int(s * .1)), (int(s * (.18 + .05 * i)), int(s * .45)), (30, 30, 50), 3, cv2.LINE_AA)
    cv2.circle(a, (int(s * .7), int(s * .3)), int(s * .16), (220, 80, 60), -1, cv2.LINE_AA)
    cv2.circle(a, (int(s * .7), int(s * .3)), int(s * .16), (20, 20, 30), 5, cv2.LINE_AA)
    cv2.putText(a, "ZRE 24", (int(s * .12), int(s * .8)), cv2.FONT_HERSHEY_SIMPLEX, 2.4, (40, 30, 90), 5, cv2.LINE_AA)
    return a.astype(np.float32)


def shots(moves=MOVES, noise=3., n=96, k=4, seed=1):
    a, r = big(n, k), np.random.default_rng(seed)
    small = [cv2.resize(SH.slide(a, dx * k, dy * k), (n, n), interpolation=cv2.INTER_AREA) for dx, dy in moves]
    return [np.uint8(np.clip(np.rint(f + r.normal(0, noise, f.shape)), 0, 255)) for f in small], cv2.resize(a, (n * 2, n * 2), interpolation=cv2.INTER_AREA)


def db(a, b, m=10):
    return 10 * np.log10(255 ** 2 / ((np.clip(a, 0, 255)[m:-m, m:-m] - b[m:-m, m:-m]) ** 2).mean())


def test_a_ramp_stays_a_ramp_when_slid():
    ramp = np.tile(np.arange(64, dtype=np.float32), (64, 1))
    for v in (.1, .37, .5, -.73, 2.25):
        assert np.abs(SH.slide(ramp, v, 0)[12:-12, 12:-12] - (ramp - v)[12:-12, 12:-12]).max() < 1e-3
        assert np.abs(SH.slide(ramp.T, 0, v)[12:-12, 12:-12] - (ramp.T - v)[12:-12, 12:-12]).max() < 1e-3


@pytest.mark.slow
def test_the_alignment_does_not_lean_to_whole_pixels():
    a = cv2.cvtColor(big(160), cv2.COLOR_RGB2GRAY)
    small = lambda v: cv2.resize(SH.slide(a, v * 4, 0), (160, 160), interpolation=cv2.INTER_AREA)     # noqa: E731
    none = np.zeros((160, 160), bool)
    for v in (.25, .37, .75):
        assert abs(-AL.align(small(0), small(v), none, none).M[0, 2] - v) < .01


def test_shifted_shots_give_back_what_one_shot_lost():
    fr, true = shots()
    r = SK.stack(fr, 2)
    one = cv2.resize(np.float32(fr[0]), None, fx=2, fy=2, interpolation=cv2.INTER_LANCZOS4)
    assert db(r.picture, true) > db(one, true) + 4
    for p, (dx, dy) in zip(r.places, MOVES):
        assert p["used"] and abs(p["shift"][0] - dx) < .03 and abs(p["shift"][1] - dy) < .03
    assert r.apart > SK.SPREAD


def test_still_shots_are_said_to_be_still_and_only_lose_noise():
    fr, true = shots([(0, 0)] * 6, noise=6.)
    r = SK.stack(fr, 2)
    assert r.apart < .05
    assert db(r.picture, true) > db(SK.stack(fr[:1], 2).picture, true)


@pytest.mark.slow
def test_a_thing_that_moved_leaves_no_ghost():
    fr, true = shots()
    for i in range(1, 6):
        cv2.rectangle(fr[i], (10 + 11 * i, 60), (18 + 11 * i, 72), (0, 200, 0), -1)
    r = SK.stack(fr, 2)
    clean = SK.stack(shots()[0], 2)
    assert db(r.picture, true) > db(clean.picture, true) - 1.5
    assert r.used[62:70, 24:72].mean() < r.used[5:50, 5:90].mean() - .5


def test_a_picture_of_something_else_is_not_used():
    fr, true = shots()
    fr[3] = np.uint8(np.random.default_rng(3).integers(0, 255, fr[3].shape))
    r = SK.stack(fr, 2)
    assert not r.places[3]["used"] or r.used.max() <= 5.5
    assert db(r.picture, true) > db(cv2.resize(np.float32(fr[0]), None, fx=2, fy=2, interpolation=cv2.INTER_LANCZOS4), true) + 3


@pytest.mark.slow
def test_turned_and_grown_shots_are_laid_too():
    a = big(160)
    def shot(deg, grow, dx):
        M = cv2.getRotationMatrix2D((319.5, 319.5), deg, grow)
        M[0, 2] += dx * 4
        return np.uint8(np.clip(np.rint(cv2.resize(cv2.warpAffine(a, M, (640, 640), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101), (160, 160), interpolation=cv2.INTER_AREA)), 0, 255))
    fr = [shot(0, 1, 0)] + [shot(d, g, x) for d, g, x in ((.6, 1.004, .4), (-.8, .996, -.7), (.3, 1.002, .9), (-.4, .998, .2))]
    true = cv2.resize(a, (320, 320), interpolation=cv2.INTER_AREA)
    assert db(SK.stack(fr, 2).picture, true) > db(cv2.resize(np.float32(fr[0]), None, fx=2, fy=2, interpolation=cv2.INTER_LANCZOS4), true) + 2


@pytest.mark.slow
@pytest.mark.parametrize("k", [1, 3])
def test_other_sizes(k):
    fr, _ = shots()
    assert SK.stack(fr, k).picture.shape == (96 * k, 96 * k, 3)


@pytest.mark.slow
def test_the_command_makes_one_or_all(tmp_path):
    from PIL import Image
    d = tmp_path / "in"
    d.mkdir()
    for i, f in enumerate(shots()[0]):
        Image.fromarray(f).save(d / f"a{i + 8}.png", dpi=(144, 144))                 # a8 … a13：番号の順に並ぶか
    assert [p.stem for p in FR.gather([d])] == [f"a{i}" for i in range(8, 14)]
    assert main(["stack", str(d), "-o", str(tmp_path / "one.png"), "--at", "0"]) == 0
    with Image.open(tmp_path / "one.png") as im:
        assert im.size == (192, 192) and round(im.info["dpi"][0]) == 144
    assert main(["stack", str(d), "-o", str(tmp_path / "all"), "--all", "--near", "1", "--no-draw"]) == 0
    assert len(list((tmp_path / "all").glob("*.png"))) == 6
    assert main(["stack", str(d), "-o", str(d), "--all"]) == 2
    assert main(["stack", str(d / "a8.png"), "-o", str(tmp_path / "x.png")]) == 2


@pytest.mark.slow
def test_only_what_changed_is_made_again(tmp_path):
    """--all をもう一度：何も変わらなければそのまま、設定や、重ねる絵のどれかが変われば作り直す"""
    from PIL import Image
    d, out = tmp_path / "in", tmp_path / "out"
    d.mkdir()
    for i, f in enumerate(shots()[0]):
        Image.fromarray(f[:40, :40]).save(d / f"{i}.png")
    go = lambda **how: [r["name"] for r in FR.run([d], out, whole=True, near=1, say=lambda *_: None, **{"draw": False, **how})["rows"] if not r.get("kept")]      # noqa: E731
    every = [f"{i}.png" for i in range(6)]
    assert go() == every and go() == []
    made = (out / "2.png").read_bytes()
    assert go(noise=30.) == every and (out / "2.png").read_bytes() != made
    assert go(noise=30., k=3) == every and Image.open(out / "2.png").size == (120, 120)
    Image.fromarray(shots()[0][0][8:48, 8:48]).save(d / "4.png")                              # 1 枚だけ差し替え：その絵を使う、前後の絵も
    assert go(noise=30., k=3) == ["3.png", "4.png", "5.png"]
    (out / "1.png").write_bytes(b"")                                                          # 途中で壊れた絵
    assert go(noise=30., k=3) == ["1.png"] and go(noise=30., k=3, again=True) == every
    (out / FR.RECORD).write_text("[]", encoding="utf-8")                                      # 前の版の記録
    assert go(noise=30., k=3) == every


@pytest.mark.slow
@pytest.mark.parametrize("draw", [False, True])
def test_near_things_that_move_more_than_far_ones_are_still_laid_together(draw):
    """視差：下（手前）ほど大きくずれる連番。絵ぜんたいで一つの動きでは合わない"""
    n, k, r = 160, 4, np.random.default_rng(4)
    a = big(n, k)
    for y in range(24, n * k, 56):                                       # どの高さにも模様がある（道の敷石のつもり）
        cv2.line(a, (0, y), (n * k, y + 20), (90, 80, 70), 4, cv2.LINE_AA)
        for x in range(y % 90, n * k, 90):
            cv2.line(a, (x, y), (x + 14, y + 56), (60, 60, 80), 4, cv2.LINE_AA)
    X, Y = np.meshgrid(np.arange(n * k, dtype=np.float32), np.arange(n * k, dtype=np.float32))
    fr = []
    for s in (0, .4, .9, 1.3, 1.8, 2.2):
        f = cv2.remap(a, X - np.float32(k * s) * (.3 + 2 * (Y / n / k) ** 2), Y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
        fr.append(np.uint8(np.clip(np.rint(cv2.resize(f, (n, n), interpolation=cv2.INTER_AREA) + r.normal(0, 2, (n, n, 3))), 0, 255)))
    true = cv2.resize(a, (n * 2, n * 2), interpolation=cv2.INTER_AREA)
    alone = SK.redraw(2)(np.float32(fr[0])) if draw else cv2.resize(np.float32(fr[0]), None, fx=2, fy=2, interpolation=cv2.INTER_LANCZOS4)
    got = SK.stack(fr, 2, draw=SK.redraw(2) if draw else None)
    assert db(got.picture, true) > db(alone, true) + 2
    assert got.used[10:-10, 10:-10].mean() > 4.5


@pytest.mark.slow
@pytest.mark.parametrize("period", [1.7, 1.45, 1.25])
def test_stripes_finer_than_a_pixel_do_not_blow_up(period):
    n, k, r = 128, 16, np.random.default_rng(1)
    a = cv2.resize(np.float32(r.uniform(60, 200, (16, 16))), (n * k, n * k), interpolation=cv2.INTER_CUBIC)
    x = np.arange(n * k) / k
    a[n * k // 4:n * k * 3 // 4, n * k // 4:n * k * 3 // 4] = (128 + 80 * np.sin(2 * np.pi * x / period))[None, n * k // 4:n * k * 3 // 4]
    r, fr = np.random.default_rng(3), []
    for i in range(16):
        dx, dy = (0, 0) if i == 0 else r.uniform(-1.5, 1.5, 2)
        b = cv2.warpAffine(a, np.float64([[1, 0, round(dx * k)], [0, 1, round(dy * k)]]), a.shape[::-1], flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT_101)
        fr.append(np.uint8(np.clip(np.rint(np.dstack([cv2.resize(b, (n, n), interpolation=cv2.INTER_AREA) + r.normal(0, 2, (n, n))] * 3)), 0, 255)))
    got = SK.stack(fr, 4).picture
    assert np.isfinite(got).all() and got.min() > -40 and got.max() < 295
    back = cv2.resize(got, (n, n), interpolation=cv2.INTER_AREA)
    assert np.abs(back - np.float32(fr[0]))[8:-8, 8:-8].mean() < 8
