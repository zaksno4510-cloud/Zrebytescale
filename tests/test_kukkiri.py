"""くっきり（kukkiri）：線の引き直し・ぼけた背景・場所の使い分け。素材は、test_kirei と bench/depth.py で描いた物だけ。"""
import importlib.util
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest
from test_kirei import U, db, made, rgba, scene, spoiled

from zrebytescale import clear as CL
from zrebytescale import faraway as FA
from zrebytescale import kirei as KR
from zrebytescale import kukkiri as KK
from zrebytescale import strokes as ST
from zrebytescale.cli import main
from zrebytescale.crop import crop
from zrebytescale.draw import picfile as PF
from zrebytescale.draw.enlargefolder import FolderError, one
from zrebytescale.film import enlarge as film

spec = importlib.util.spec_from_file_location("depth", Path(__file__).resolve().parents[1] / "bench" / "depth.py")
depth = importlib.util.module_from_spec(spec)
spec.loader.exec_module(depth)


def along(a, k=4, side=112):
    """顔の輪郭（だ円の線）の下半分を、線を横切りながらたどる → 場所ごとの (深さ, 太さ, 中心)。長さは入力の px"""
    v, n = np.linspace(.12 * np.pi, .88 * np.pi, 240), side * k
    nx, ny = np.cos(v) / .3, np.sin(v) / .36
    m, r = np.hypot(nx, ny), np.arange(-2.5 * k, 2.5 * k + .01, .25)
    x = (.5 + .3 * np.cos(v))[:, None] * n - .25 + r * (nx / m)[:, None]             # .25：描いた時の画素の真ん中が、縮めた絵で来る所
    y = (.55 + .36 * np.sin(v))[:, None] * n - .25 + r * (ny / m)[:, None]
    q = cv2.remap(np.float32(a[..., :3]) @ CL.LUMA, np.float32(x), np.float32(y), cv2.INTER_LINEAR)
    deep = np.minimum(q[:, :6].mean(1), q[:, -6:].mean(1)) - q.min(1)
    line = q < (q.min(1) + deep / 2)[:, None]
    return deep, line.sum(1) * .25 / k, (line * r).sum(1) / line.sum(1) / k


@pytest.fixture(scope="module")
def deep():
    """ぼけた背景の前に立つ、はっきりした人物：(入力, 2 倍の答え, 2 倍で見た人物 0〜1)"""
    return depth.scene(2.6)


@pytest.fixture(scope="module")
def drawn(deep):
    f = deep[0]
    way = KR.decide(rgba(f))
    size = (2 * f.shape[1], 2 * f.shape[0])
    return KR.enlarge(rgba(f), size, way=way)[0], KK.enlarge(rgba(f), size, way=way)[0], KK.enlarge(rgba(f), size, way=way, back=False)[0]


@pytest.fixture(scope="module")
def face():
    big = scene()
    n = big.shape[0]
    cv2.circle(big, (int(.5 * n), int(.68 * n)), int(.9 * U), (150, 90, 80), -1, cv2.LINE_AA)                     # 鼻先の、小さな印
    f = spoiled(big, .8)
    way = KR.decide(rgba(f))
    return big, f, KR.enlarge(rgba(f), (448, 448), way=way)[0], KK.enlarge(rgba(f), (448, 448), way=way)


@pytest.mark.slow
def test_a_line_becomes_even():
    """線の濃さ・太さ・位置のむらが減る。濃さと太さは「きれい」と同じくらい"""
    big = scene()
    f = spoiled(big, .8, noise=3)
    way = KR.decide(rgba(f))
    before, (X, told) = along(KR.enlarge(rgba(f), (448, 448), way=way)[0]), KK.enlarge(rgba(f), (448, 448), way=way)
    after = along(X)
    for a, b, much in zip(before, after, (.65, .7, .85)):
        assert b.std() < much * a.std()
    assert np.median(after[0]) > .95 * np.median(before[0]) and np.median(after[1]) < 1.02 * np.median(before[1])
    assert told["strokes"] > .1


@pytest.mark.slow
def test_a_small_mark_does_not_vanish(face):
    big, _, _, (X, _) = face
    T = made(big, 4)

    def deep_of(a):
        y = np.float32(a[..., :3]) @ CL.LUMA
        return y[300:309, 200:248].mean() - y[298:312, 218:230].min()
    assert deep_of(X) > .6 * deep_of(T)


@pytest.mark.slow
def test_threads_do_not_change_the_picture(face):
    _, f, _, (X, _) = face
    assert np.array_equal(KK.enlarge(rgba(f), (448, 448), way=KR.decide(rgba(f)), threads=1)[0], X)


def test_no_mark_where_the_tiles_meet():
    """升に分けて描いて、混ぜて戻す。引き直す割合が 0 なら、どんな大きさの絵でも、1 画素も変わらない"""
    r = np.random.default_rng(0)
    for h, w in ((1, 1), (3, 200), (177, 5), (180, 361)):
        f, out = np.float32(r.integers(0, 256, (h, w, 3))), np.uint8(r.integers(0, 256, (h * KK.K, w * KK.K, 3)))
        new = out.copy()
        KK._strokes(new, f, CL.Dirt(.6, 1., .6, 0., 0.), 20., np.zeros((h, w), np.float32), 2)
        assert np.array_equal(new, out)


@pytest.mark.slow
def test_strength_zero_keeps_the_lines_of_kirei(face):
    _, f, kirei, (X, _) = face
    way = KR.decide(rgba(f))
    plain, told = KK.enlarge(rgba(f), (448, 448), way=way, much=0., back=False)
    assert np.array_equal(plain, kirei) and told["strokes"] == 0
    half = np.float32(KK.enlarge(rgba(f), (448, 448), way=way, much=.5, back=False)[0])
    full = np.float32(X)
    assert 0 < np.abs(half - plain).mean() < .7 * np.abs(full - plain).mean()


def test_tangled_places_are_left_alone():
    r, n = np.random.default_rng(0), 160
    a = np.full((n, n, 3), (60, 90, 50), np.uint8)
    for _ in range(700):                                                             # 左半分：いろいろな向きの葉
        c = (int(r.uniform(0, 70)), int(r.uniform(0, n)))
        cv2.ellipse(a, c, (4, 2), float(r.uniform(0, 180)), 0, 360, tuple(int(v) for v in r.integers((60, 100, 30), (190, 220, 90))), -1, cv2.LINE_AA)
    a[:, 80:] = (240, 225, 210)
    cv2.line(a, (120, 0), (128, n), (60, 40, 40), 2, cv2.LINE_AA)                     # 右半分：長い線が 1 本
    q = KK.clean(np.float32(a))
    assert q[10:-10, 10:60].mean() < .2 and q[20:-20, 118:130].max(1).min() > .9
    assert q[:, 145:].max() < .05                                                    # 平らな所は、引き直す物が無い


def test_blurred_background_is_found_and_the_figure_is_not(deep):
    f, _, m = deep
    way = KR.decide(rgba(f))
    far, wide, hard = FA.find(np.float32(f), way.dirt.blur, way.dirt.noise)
    body = cv2.resize(m, f.shape[1::-1], interpolation=cv2.INTER_AREA)
    assert far[body < .01].mean() > .75
    assert far[cv2.erode(body, np.ones((9, 9))) > .99].mean() < .05
    assert 1.8 < np.median(wide[far > .5]) < 3.4                                     # 本当は 2.6
    dark = cv2.erode(np.float32(f) @ CL.LUMA, np.ones((9, 9))) < 90                  # 窓の暗い町は、境のある物。空は、柔らかい物
    assert hard[dark & (far > .5)].mean() > .55 > 4 * hard[:30, 150:180].mean()


@pytest.mark.slow
def test_clouds_are_not_carved():
    """空の雲は、もともと柔らかい。境を立てると、ろうが溶けたような形になる"""
    f, T = depth.sky(4, 160)
    a = rgba(f)
    way = KK.behind(a, KK.Way(**vars(KR.decide(a))))
    far, hard = way.far[..., 0], way.far[..., 2]
    assert far.mean() > .5 and hard[far > .5].mean() < .1
    carved = way.far.copy()
    carved[..., 2] = 1
    new, old = (np.float32(KK.enlarge(a, T.shape[1::-1], way=w)[0][..., :3]) for w in (way, replace(way, far=carved)))
    everywhere = np.ones(T.shape[:2], bool)
    assert db(new, T, everywhere) > db(old, T, everywhere) + 1.5
    plain, some = (np.quantile(np.abs(np.diff(p, axis=1)).max(2), .99) for p in (np.float32(T), new))
    assert some > 1.2 * plain                                                        # 形はそのままで、縁ははっきりする


@pytest.mark.slow
def test_blurred_background_is_mended(deep, drawn):
    f, T, m = deep
    kirei, X, _ = drawn
    back = depth.behind(m)
    assert db(X, T, back) > db(kirei, T, back) + 1.5
    assert db(X, T, back) > db(cv2.resize(f, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC), T, back) + 1.5


@pytest.mark.slow
def test_the_figure_is_the_same_with_and_without_its_background(deep, drawn):
    _, X, kept = drawn
    body = cv2.erode(deep[2], np.ones((15, 15))) > .99
    d = np.abs(np.float32(X[..., :3]) - np.float32(kept[..., :3])).max(2)
    assert d[body].mean() < .5 and np.quantile(d[body], .999) < 24


@pytest.mark.slow
def test_a_sharp_picture_has_no_far_place(face):
    big, *_ = face
    f = made(big, 1)                                                                 # ほおの赤みは、もともと柔らかい塗り。ぼけではない
    assert FA.find(np.float32(f), 0., 1.)[0].max() == 0
    soft = cv2.GaussianBlur(f, (0, 0), 1.5)                                          # 絵ぜんたいが同じだけぼけた物は、背景ではなく、絵のぼけとして直す
    assert FA.find(np.float32(soft), 1.5, 1.)[0].mean() < .05


def test_chains_follow_the_lines():
    a = np.zeros((90, 100), bool)
    a[10, 5:40] = True                                                               # まっすぐな線
    for i in range(20):                                                              # ななめの線
        a[20 + i, 10 + i] = True
    a[50, 50:80] = a[40:58, 65] = True                                               # 十字
    a[70, 10:50] = a[71:85, 30] = True                                               # 横の線の途中から、下へ枝が出る
    y, x = np.mgrid[:90, :100]
    ring = ST.thin8(np.abs(np.hypot(y - 20, x - 75) - 10) < .5)
    at, size, joined = ST.chains(a | ring, 4)
    path = np.split(at, np.cumsum(size)[:-1])
    assert all(np.abs(np.diff(p, axis=0)).max() == 1 for p in path)                  # となりどうしが、つながっている
    free = sorted(len(p) for p, j in zip(path, joined) if not j.any())
    assert free == [18, 20, 30, 35, 40]                                              # 十字は、またいで続く 2 本。枝のある線も、1 本のまま
    assert [len(p) for p, j in zip(path, joined) if j.sum() == 1] == [15]            # 枝は、片方の端だけが、つながっている
    assert [len(p) for p, j in zip(path, joined) if j.all()] == [int(ring.sum())]    # 輪には、端が無い
    seen = np.zeros_like(a)
    seen[tuple(np.int32(at).T[::-1])] = True
    assert np.array_equal(seen, a | ring)


def test_chains_of_nothing():
    for a in (np.zeros((9, 9), bool), np.eye(9, dtype=bool) & False, np.ones((1, 1), bool)):
        at, size, joined = ST.chains(a, 3)
        assert len(at) == 0 and len(size) == 0 and joined.shape == (0, 2)


@pytest.mark.slow
def test_crop_draws_the_same_as_the_whole(deep):
    f = rgba(deep[0])
    whole, _ = one(f, 2, "kukkiri")
    part, told = crop(f, (60, 60, 96, 80), 2, method="kukkiri")
    assert part.shape == (160, 192, 4) and told["way"] == "kukkiri" and told["far"] > .3
    d = np.abs(np.float32(part) - np.float32(whole[120:280, 120:312])).max(2)
    assert d.mean() < 2 and (d >= 24).mean() < .01


@pytest.mark.slow
def test_options(face, tmp_path):
    _, f, _, _ = face
    with pytest.raises(FolderError, match="kukkiri"):
        one(rgba(f), 2, "kirei", strength=50)
    with pytest.raises(FolderError, match="0〜100"):
        one(rgba(f), 2, "kukkiri", strength=120)
    with pytest.raises(FolderError, match="自分で決めます"):
        one(rgba(f), 2, "kukkiri", unblur=True)
    small = f[40:88, 40:88]
    PF.write(tmp_path / "a.png", rgba(small), None)
    assert main(["folder", str(tmp_path / "a.png"), "-o", str(tmp_path / "out"), "--method", "kukkiri", "--strength", "60", "--bokeh", "残す"]) == 0
    assert PF.read(tmp_path / "out" / "a.png")[0].shape == (96, 96, 4)
    assert main(["crop", str(tmp_path / "a.png"), "-o", str(tmp_path / "b.png"), "--box", "8,8,20,20", "--scale", "3", "--method", "kukkiri"]) == 0
    assert PF.read(tmp_path / "b.png")[0].shape == (60, 60, 4)
    assert main(["crop", str(tmp_path / "a.png"), "-o", str(tmp_path / "c.png"), "--box", "8,8,20,20", "--strength", "60"]) == 2


@pytest.mark.slow
def test_frames_keep_what_stands_still(deep):
    """連番：動いた所だけを描き直し、止まっている所は 1 画素も変わらない"""
    f = rgba(deep[0])[40:200, 30:190]
    frames = []
    for i in range(3):
        g = f.copy()
        g[20:30, 20 + 6 * i:32 + 6 * i, :3] = (220, 60, 60)
        frames.append(np.ascontiguousarray(g))
    out = list(film(frames, 2, method="kukkiri"))
    assert [t["way"] for _, t in out] == ["kukkiri"] * 3 and out[1][1]["drawn"] < .7
    a, b = (np.int32(q[0]) for q in out[:2])
    assert not (a != b)[150:].any()
    whole = np.int32(one(frames[2], 2, "kukkiri")[0])
    d = np.abs(np.int32(out[2][0]) - whole).max(2)
    assert d.mean() < 1.5 and (d >= 24).mean() < .02
