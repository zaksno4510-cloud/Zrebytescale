"""絵ごとに混ぜ具合を決める拡大（auto）と、診断。絵はすべて、その場で描く。"""
import cv2
import numpy as np
import pytest

from zrebytescale import auto as AU
from zrebytescale.diagnose import look
from zrebytescale.draw.enlargefolder import one


def cel(n=512, seed=2):
    """線画：濃い線と平らな面（4 倍で描いて縮めるので、ふちはなめらか）"""
    r, a = np.random.default_rng(seed), np.full((n * 4, n * 4, 3), 235, np.uint8)
    for _ in range(14):
        c, s = tuple(int(v) for v in r.integers(0, n * 4, 2)), tuple(int(v) for v in r.integers(n // 4, n, 2))
        turn, col = int(r.integers(0, 180)), tuple(int(v) for v in r.integers(60, 240, 3))
        cv2.ellipse(a, c, s, turn, 0, 360, col, -1, cv2.LINE_AA)
        cv2.ellipse(a, c, s, turn, 0, 360, (30, 24, 40), 14, cv2.LINE_AA)
    return cv2.resize(a, (n, n), interpolation=cv2.INTER_AREA)


def small(a, k=2):
    return cv2.resize(a, None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA)


def rgba(a):
    return np.ascontiguousarray(np.dstack([a, np.full(a.shape[:2], 255, np.uint8)]))


def off(a, b):
    return float(np.sqrt(((np.float32(a) - np.float32(b)) ** 2).mean()))


@pytest.mark.slow
def test_auto_beats_both_ways_it_is_made_from():
    from zrebytescale.draw.enlarge_set import picture
    T = cel()
    f = rgba(small(T))
    got, how = AU.enlarge(f, (512, 512))
    assert got.shape == (512, 512, 4) and how["tried"] and (got[..., 3] == 255).all()
    plain = cv2.resize(f[..., :3], (512, 512), interpolation=cv2.INTER_LANCZOS4)
    assert off(got[..., :3], T) < off(plain, T) * .8
    assert off(got[..., :3], T) < off(picture(f, 2, "split", "cel")[..., :3], T)
    assert off(small(got[..., :3]), f[..., :3]) < 1.5, "縮めたら入力に戻る"


def test_clear_places_stay_clear_and_do_not_stain_the_edge():
    a = np.zeros((160, 160, 4), np.uint8)
    a[..., :3] = (0, 255, 0)                                      # 透明な所の、見えない緑
    cv2.circle(a, (80, 80), 50, (200, 40, 40, 255), -1)
    got, _ = AU.enlarge(a, (320, 320))
    assert got[4, 4, 3] == 0 and got[160, 160, 3] == 255
    rim = (got[..., 3] > 40) & (got[..., 3] < 215)
    assert rim.any() and got[..., 1][rim].mean() < 90


def test_a_picture_too_small_to_try_is_drawn():
    got, how = AU.enlarge(rgba(small(cel(128))), (128, 128))
    assert got.shape == (128, 128, 4) and not how["tried"]


@pytest.mark.parametrize("kind", ["clean", "noise", "blur", "jpeg"])
def test_each_harm_is_told_from_the_others(kind):
    a = cel()
    b = {"clean": lambda: a,
         "noise": lambda: np.uint8(np.clip(a + np.random.default_rng(0).normal(0, 6, a.shape), 0, 255)),
         "blur": lambda: cv2.GaussianBlur(a, (0, 0), 1.6),
         "jpeg": lambda: cv2.imdecode(cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, 40])[1], 1)}[kind]()
    t = look(rgba(b))
    assert t.blurred == (kind == "blur")
    assert t.jpeg == (kind == "jpeg")
    assert (t.noise > 5) == (kind == "noise")


def test_only_a_harmed_picture_is_mended():
    a = cel(256)
    got, told = one(rgba(a), 1.)
    assert (got[..., :3] == a).all() and "unblur" not in told and "denoise" not in told
    soft = cv2.GaussianBlur(a, (0, 0), 1.5)
    got, told = one(rgba(soft), 1.)
    assert told["unblur"] and off(got[..., :3], a) < off(soft, a) * .7


@pytest.mark.slow
def test_a_large_picture_drawn_in_pieces_shows_no_seams(monkeypatch):
    """大きな絵は升に分けて描き直す。分けなかった時と、継ぎ目の所でも同じ絵になる"""
    f = rgba(small(cel(560)))
    whole, _ = AU.enlarge(f, (560, 560))
    monkeypatch.setattr(AU, "WHOLE", 1)
    monkeypatch.setattr(AU, "PIECE", 96)
    apart, _ = AU.enlarge(f, (560, 560))
    away = np.abs(whole[..., :3].astype(int) - apart[..., :3]).max(2)
    assert away.mean() < .6 and (away > 24).mean() < .004
    seams = np.linspace(0, 280 - AU.LAP, 1 + int(np.ceil((280 - AU.LAP) / 96))).round().astype(int)[1:-1] * 2 + AU.LAP
    assert max(away[:, s - 4:s + 4].mean() for s in seams) < 1.2


def test_pieces_are_joined_to_the_same_picture():
    """升をそのまま返せば、元の絵に戻る（場所のずれも、透明な所の抜けも無い）"""
    r = np.random.default_rng(1).integers(0, 256, (700, 830, 4), np.uint8)
    twice = lambda q, s: cv2.resize(q, s, interpolation=cv2.INTER_NEAREST)               # noqa: E731
    assert np.array_equal(AU.in_pieces(r, 2, twice), twice(r, (1660, 1400)))
    tiny = r[:20, :30]
    assert np.array_equal(AU.in_pieces(np.ascontiguousarray(tiny), 3, twice), twice(tiny, (90, 60)))


@pytest.mark.parametrize("s", (.5, 1., 3.))
@pytest.mark.parametrize("far", (False, True))
def test_mixing_in_bands_is_the_same_as_at_once(monkeypatch, far, s):
    """帯に分けても、一度に作っても、同じ（OpenCV 4.x では、帯の明暗の幅や、行の番号で、答えが少し変わっていた）"""
    f, r = np.float32(small(cel())), np.random.default_rng(0)
    L, D = f + r.normal(0, 4, f.shape).astype(np.float32), f + r.normal(0, 9, f.shape).astype(np.float32)
    at_once = AU._parts(L, D, s, far)
    for band in (17, 50):
        monkeypatch.setattr(AU, "BAND", band)
        for at, parts in AU._bands(L, D, s, far):
            assert max(np.abs(a[at] - b).max() for a, b in zip(at_once, parts)) < .002


def test_less_free_memory_means_fewer_at_once(monkeypatch):
    from zrebytescale import room
    assert room.free() > 1e8
    monkeypatch.setattr(room.cv2, "getNumThreads", lambda: 8)
    for free, n in ((1e8, 1), (1.1e9, 2), (2e10, 4)):
        monkeypatch.setattr(room, "free", lambda free=free: free)
        assert room.at_once(3e8) == n
