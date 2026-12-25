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
