"""くっきり（kukkiri）：線の引き直し・ぼけた背景・場所の使い分け。素材は、ここと test_kirei で描いた物だけ。"""
import cv2
import numpy as np
import pytest
from test_kirei import U, db, made, rgba, rims, scene, spoiled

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


def steep(a, where):
    """輪郭の切り立ち方"""
    y = np.float32(a[..., :3]) @ CL.LUMA
    return float(np.hypot(cv2.Sobel(y, 5, 1, 0), cv2.Sobel(y, 5, 0, 1))[where].mean())


def town(side):
    """線の無い、塗りだけの背景：建物・窓・葉。U 倍の細かさ（RGB）"""
    r, n = np.random.default_rng(3), side * U
    a = np.full((n, n, 3), (170, 200, 225), np.uint8)
    for i in range(7):
        x, w, y = int(i * n / 7), int(n / 7 * .92), int(r.uniform(.15, .5) * n)
        cv2.rectangle(a, (x, y), (x + w, n), tuple(int(v) for v in r.integers(90, 190, 3)), -1)
        for q in range(y + n // 24, n, n // 9):
            cv2.rectangle(a, (x + w // 4, q), (x + w * 3 // 4, q + n // 20), (238, 222, 170) if r.random() < .5 else (60, 70, 96), -1)
    for _ in range(26):
        cv2.ellipse(a, tuple(int(v) for v in r.uniform(0, 1, 2) * (n, .3 * n)), (n // 26, n // 40), float(r.uniform(0, 180)), 0, 360, (70, int(r.integers(120, 190)), 80), -1, cv2.LINE_AA)
    return a


def figure(side):
    """手前の人物らしい物：(色, 不透明さ 0〜1)。U 倍の細かさ"""
    n = side * U
    a, m = np.zeros((n, n, 3), np.uint8), np.zeros((n, n), np.uint8)
    for page, fill, line in ((a, (250, 224, 208), (64, 40, 48)), (m, 255, 255)):
        body = np.int32(np.float32([[.36, 1.02], [.42, .62], [.62, .62], [.72, 1.02]]) * n)
        for c, wide in ((fill, -1), (line, int(1.6 * U))):
            cv2.fillPoly(page, [body], (120, 130, 190) if page is a else 255) if wide < 0 else cv2.polylines(page, [body], True, c, wide, cv2.LINE_AA)
            cv2.ellipse(page, (int(.52 * n), int(.45 * n)), (int(.13 * n), int(.17 * n)), 0, 0, 360, c, wide, cv2.LINE_AA)
    for x in (.47, .57):
        cv2.ellipse(a, (int(x * n), int(.46 * n)), (int(.018 * n), int(.03 * n)), 0, 0, 360, (60, 70, 150), -1, cv2.LINE_AA)
    return a, np.float32(m[..., None]) / 255


@pytest.fixture(scope="module")
def deep():
    """ぼけた背景の前に立つ、はっきりした人物：(入力, 2 倍の答え, 2 倍で見た人物 0〜1)"""
    side = 224
    back, (body, m) = np.float32(town(side)), figure(side)
    seen = cv2.GaussianBlur(back, (0, 0), 2.6 * U) * (1 - m) + body * m
    return np.uint8(np.rint(made(seen, 1))), made(back * (1 - m) + body * m, 2), made(m, 2)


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


def test_lines_are_thin_and_dark_again(face):
    big, f, kirei, (X, told) = face
    T = made(big, 4)
    edge = rims(T)
    assert steep(X, edge) > 1.04 * steep(kirei, edge)                                # 「きれい」より、縁が切り立つ
    assert db(X, T, edge) > db(cv2.resize(f, (448, 448), interpolation=cv2.INTER_CUBIC), T, edge) + 2
    assert told["strokes"] > .1


def test_a_small_mark_does_not_vanish(face):
    big, _, _, (X, _) = face
    T = made(big, 4)

    def deep_of(a):
        y = np.float32(a[..., :3]) @ CL.LUMA
        return y[300:309, 200:248].mean() - y[298:312, 218:230].min()
    assert deep_of(X) > .6 * deep_of(T)


def test_threads_do_not_change_the_picture(face):
    _, f, _, (X, _) = face
    assert np.array_equal(KK.enlarge(rgba(f), (448, 448), way=KR.decide(rgba(f)), threads=1)[0], X)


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
    far, wide = FA.find(np.float32(f), way.dirt.blur, way.dirt.noise)
    body = cv2.resize(m[..., 0] if m.ndim == 3 else m, f.shape[1::-1], interpolation=cv2.INTER_AREA)
    assert far[body < .01].mean() > .75
    assert far[cv2.erode(body, np.ones((9, 9))) > .99].mean() < .05
    assert 1.8 < np.median(wide[far > .5]) < 3.4                                     # 本当は 2.6


def test_blurred_background_is_mended(deep, drawn):
    f, T, m = deep
    kirei, X, _ = drawn
    m = m[..., 0] if m.ndim == 3 else m
    back = (cv2.dilate(m, np.ones((41, 41))) < .01)
    back[:16], back[-16:], back[:, :16], back[:, -16:] = False, False, False, False
    assert db(X, T, back) > db(kirei, T, back) + 1.5
    assert db(X, T, back) > db(cv2.resize(f, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC), T, back) + 1.5


def test_the_figure_is_the_same_with_and_without_its_background(deep, drawn):
    m = deep[2][..., 0] if deep[2].ndim == 3 else deep[2]
    _, X, kept = drawn
    body = cv2.erode(m, np.ones((15, 15))) > .99
    d = np.abs(np.float32(X[..., :3]) - np.float32(kept[..., :3])).max(2)
    assert d[body].mean() < .5 and np.quantile(d[body], .999) < 24


def test_a_sharp_picture_has_no_far_place(face):
    big, *_ = face
    f = made(big, 1)                                                                 # ほおの赤みは、もともと柔らかい塗り。ぼけではない
    assert FA.find(np.float32(f), 0., 1.)[0].max() == 0
    soft = cv2.GaussianBlur(f, (0, 0), 1.5)                                          # 絵ぜんたいが同じだけぼけた物は、背景ではなく、絵のぼけとして直す
    assert FA.find(np.float32(soft), 1.5, 1.)[0].mean() < .05


def test_chains_follow_the_lines():
    a = np.zeros((60, 90), bool)
    a[10, 5:40] = True                                                               # まっすぐな線
    for i in range(20):                                                              # ななめの線
        a[20 + i, 10 + i] = True
    a[50, 50:80] = a[40:58, 65] = True                                               # 十字
    y, x = np.mgrid[:60, :90]
    ring = np.uint8(np.abs(np.hypot(y - 20, x - 65) - 10) < .5)
    ring = ST.thin8(ring > 0)
    at, size, joined = ST.chains(a | ring, 4)
    ends = np.cumsum(size)
    path = [at[e - n:e] for e, n in zip(ends, size)]
    assert all(np.abs(np.diff(p, axis=0)).max() == 1 for p in path)                  # となりどうしが、つながっている
    whole = [q for q, j in zip(path, joined) if not j.any()]
    assert sorted(len(q) for q in whole) == [20, 35]                                 # 分かれ目の無い 2 本は、1 本のまま
    assert sum(j.sum() == 1 for j in joined) == 4                                    # 十字は、真ん中で切れた 4 本
    assert sum(j.all() for j in joined) == 1                                         # 輪は、どこも切れていない
    seen = np.zeros_like(a)
    seen[tuple(np.int32(at).T[::-1])] = True
    assert (seen == (a | ring)).mean() > .998


def test_chains_of_nothing():
    for a in (np.zeros((9, 9), bool), np.eye(9, dtype=bool) & False, np.ones((1, 1), bool)):
        at, size, joined = ST.chains(a, 3)
        assert len(at) == 0 and len(size) == 0 and joined.shape == (0, 2)


def test_crop_draws_the_same_as_the_whole(deep):
    f = rgba(deep[0])
    whole, _ = one(f, 2, "kukkiri")
    part, told = crop(f, (60, 60, 96, 80), 2, method="kukkiri")
    assert part.shape == (160, 192, 4) and told["way"] == "kukkiri" and told["far"] > .3
    d = np.abs(np.float32(part) - np.float32(whole[120:280, 120:312])).max(2)
    assert d.mean() < 2 and (d >= 24).mean() < .01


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
