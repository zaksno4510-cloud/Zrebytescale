"""位置合わせ（measure/align.py）：ずれ・回り・大きさを当てること、そして、自分で言う誤差が本当の誤差と合っていること。
絵は、ほかの試験やベンチと別の作り方（重なった多角形・つぶつぶ・木目のような筋）で描く。ぼけも、ガウスだけでなく、丸いピンぼけと手ぶれで試す。"""
import cv2
import numpy as np
import pytest

from zrebytescale.measure import align as AL

N = 180


def picture(kind: str, seed: int, n: int = 3 * N) -> np.ndarray:
    r = np.random.default_rng(1000 + seed)
    if kind == "多角形":
        a = np.full((n, n), 128., np.float32)
        for _ in range(60):
            cv2.fillPoly(a, [np.int32(r.uniform(0, n, 2) + r.normal(0, n / 10, (5, 2)))], float(r.uniform(20, 235)), cv2.LINE_AA)
        return a
    if kind == "つぶつぶ":
        a = np.full((n, n), 60., np.float32)
        for _ in range(260):
            cv2.circle(a, tuple(map(int, r.uniform(0, n, 2))), int(r.uniform(3, 14)), float(r.uniform(90, 240)), -1, cv2.LINE_AA)
        return a
    y, x = np.mgrid[:n, :n] / n
    bent = x + .08 * np.sin(5 * y + r.uniform(0, 6)) + .04 * np.sin(17 * y + 3 * x)
    return np.float32(128 + 55 * np.sin(60 * bent) + 35 * np.sin(23 * y + 9 * bent + r.uniform(0, 6)))


def blur(a: np.ndarray, how: str) -> np.ndarray:
    k = np.zeros((13, 13), np.float32)
    if how == "ピンぼけ":
        cv2.circle(k, (6, 6), 4, 1., -1, cv2.LINE_AA)
    elif how == "手ぶれ":
        cv2.line(k, (2, 4), (10, 8), 1., 1, cv2.LINE_AA)
    else:
        return cv2.GaussianBlur(a, (0, 0), 1.2)
    return cv2.filter2D(a, -1, k / k.sum())


def pair(kind, seed, how="ガウス", noise=2.):
    """(基準, 調べる絵, 調べる絵の場所 → 基準の場所の 2×3)。3 倍細かい絵から、別々に縮めて作る"""
    r = np.random.default_rng(seed)
    a, turn, size, move = picture(kind, seed), np.radians(r.uniform(-4, 4)), r.uniform(.96, 1.04), r.uniform(-5, 5, 2)
    c = (N - 1) / 2
    A = size * np.float64([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
    M = np.column_stack([A, c + move - A @ (c, c)])
    up = lambda q: np.vstack([np.column_stack([q[:, :2], 3 * q[:, 2] + 1 - q[:, :2] @ (1., 1.)]), (0, 0, 1)])[:2]              # noqa: E731    細かい絵の上での、同じ動き（画素のまん中の差も入れる）
    seen = cv2.warpAffine(a, up(M), (3 * N, 3 * N), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT_101)
    small = lambda q: cv2.resize(blur(q, how), (N, N), interpolation=cv2.INTER_AREA) + np.float32(r.normal(0, noise, (N, N)))     # noqa: E731
    return small(a), small(seen), M


def off(M, true) -> float:
    """四隅での、場所の誤りのいちばん大きい所（px）"""
    at = np.float64([[x, y, 1] for x in (0, N - 1) for y in (0, N - 1)])
    return float(np.hypot(*((M - true) @ at.T)).max())


NONE = np.zeros((N, N), bool)


@pytest.mark.parametrize("kind", ("多角形", "つぶつぶ", "筋"))
@pytest.mark.parametrize("how", ("ガウス", "ピンぼけ", "手ぶれ"))
def test_shift_turn_and_size_are_found(kind, how):
    ref, test, true = pair(kind, 1, how)
    got = AL.align(ref, test, NONE, NONE)
    assert got.how == "重ねた" and off(got.M, true) < .1


@pytest.mark.slow
@pytest.mark.parametrize("noise", (2., 12.))
def test_the_error_it_tells_is_the_error_it_makes(noise):
    """自分で言う誤差（四隅の、縦か横の 1 標準偏差）と、本当の誤差（四隅のうち、いちばん大きくずれた所の長さ）の比。
    見積もりが正しければ、比のまん中は 1.5〜1.8、9 割が 2.8 より小さくなる（乱数で確かめた値）。大きければ、誤差を小さく言いすぎている"""
    share = []
    for kind in ("多角形", "つぶつぶ", "筋"):
        for seed in range(10, 18):
            ref, test, true = pair(kind, seed, ("ガウス", "ピンぼけ", "手ぶれ")[seed % 3], noise)
            got = AL.align(ref, test, NONE, NONE)
            assert got.how == "重ねた"
            share.append(off(got.M, true) / got.error)
    share = np.sort(share)
    assert .7 < np.median(share) < 2 and np.quantile(share, .9) < 3


def test_it_says_so_when_there_is_nothing_to_hold_on_to():
    r = np.random.default_rng(3)
    a, b = (np.float32(r.normal(128, 3, (N, N))) for _ in range(2))
    assert AL.align(a, b, NONE, NONE).how != "重ねた"
    ref, _, _ = pair("多角形", 2)
    _, other, _ = pair("つぶつぶ", 2)
    assert AL.align(ref, other, NONE, NONE).how != "重ねた"
    same = AL.align(ref, ref + np.float32(r.normal(0, 2, ref.shape)), NONE, NONE)
    assert same.how == "そのまま" and np.array_equal(same.M, np.eye(2, 3))
