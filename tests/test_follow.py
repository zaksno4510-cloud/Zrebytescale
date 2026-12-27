"""同じ画素をたどる（follow）：動いても、同じ物は基準のコマの絵から取る。違う物が写っている所は、取らない。素材は、ここで描いた物だけ。"""
import cv2
import numpy as np
import pytest
from test_film import U, made, scene, shot, small

from zrebytescale import follow as W

N = 5
MOVES = {"横へ": lambda t: (0., 1., 1.37 * t, .41 * t), "回る": lambda t: (1.3 * t, 1., 0., 0.), "寄る": lambda t: (0., 1 + .012 * t, .3 * t, 0.)}


def matrix(turn, size, dx, dy, side=96):
    """1 コマ目の px → t コマ目の px（2×3）"""
    M = cv2.getRotationMatrix2D(((side - 1) / 2,) * 2, turn, size)
    M[:, 2] += dx, dy
    return M


def fine(M, u=U):
    """入力の px の動きを、u 倍の細かさの絵の動きに"""
    G = np.array(M, float)
    c = (u - 1) / 2
    G[:, 2] = u * M[:, 2] + c - M[:, :2] @ [c, c]
    return G


def moved(big, M):
    return cv2.warpAffine(np.float32(big), fine(M), big.shape[1::-1], flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)


@pytest.fixture
def alone(monkeypatch):
    """たどらない時（前後のコマとつなぐだけ）の結果"""
    def run(frames, *a, **how):
        with monkeypatch.context() as m:
            m.setattr(W.Follow, "seek", lambda s, *q: [])
            m.setattr(W.Follow, "keep", lambda s, *q: None)
            return made(frames, *a, **how)[0]
    return run


def shimmer(pics, ways, k=2):
    """動きを戻して重ねた時の、コマからコマへの変わり方（端は除く）"""
    back = [cv2.warpAffine(np.float32(p[..., :3]), fine(M, k), p.shape[1::-1], flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP) for p, M in zip(pics, ways)]
    return float(np.mean([np.abs(a - b)[24:-24, 24:-24].mean() for a, b in zip(back, back[1:])]))


def far(pics, bigs):
    return float(np.mean([np.sqrt(((np.float32(p[..., :3]) - small(b, U // 2)) ** 2).mean()) for p, b in zip(pics, bigs)]))


@pytest.mark.slow
@pytest.mark.parametrize("name", MOVES)
def test_a_moving_picture_keeps_the_same_drawing(name, alone):
    ways = [matrix(*MOVES[name](t)) for t in range(N)]
    bigs = [moved(scene(), M) for M in ways]
    frames = [shot(b, seed=i) for i, b in enumerate(bigs)]
    new, old = made(frames, method="kirei")[0], alone(frames, method="kirei")
    assert shimmer(new, ways) < .8 * shimmer(old, ways)
    assert far(new, bigs) < 1.02 * far(old, bigs)


@pytest.mark.parametrize("name", MOVES)
def test_the_place_is_read_to_a_small_part_of_a_pixel(name, monkeypatch):
    ways = [matrix(*MOVES[name](t)) for t in range(N)]
    seen, seek = [], W.Follow.seek
    monkeypatch.setattr(W.Follow, "seek", lambda s, *a: seen.append(seek(s, *a)) or seen[-1])
    made([shot(moved(scene(), M), seed=i) for i, M in enumerate(ways)])
    p = np.array([[30, 30], [66, 30], [30, 66], [66, 66.]])
    for M, same in list(zip(ways, seen))[1:]:
        best = max(same, key=lambda s: s.good.sum())
        assert np.abs(W._put(cv2.invertAffineTransform(M), p) - W._put(best.way, p)).max() < .08


def walking(t, side=128):
    """止まった街の前を、人が横へ動く"""
    n = side * U
    p = lambda *q: tuple(int(round(v * n)) for v in q)                                               # noqa: E731
    a = np.full((n, n, 3), (150, 200, 232), np.uint8)
    for i in range(6):
        for j in range(5):
            cv2.rectangle(a, p(.03 + .165 * i, .06 + .19 * j), p(.12 + .165 * i, .16 + .19 * j), (60 + 30 * i, 90, 200 - 25 * j), -1)
    face, x = scene(64), int(round((26 + 1.7 * t) * U))
    on = np.zeros(face.shape[:2], np.uint8)
    cv2.ellipse(on, (32 * U, int(.55 * 64 * U)), (int(.3 * 64 * U), int(.36 * 64 * U)), 0, 0, 360, 1, -1)
    spot = a[32 * U:96 * U, x:x + 64 * U]
    spot[on > 0] = face[on > 0]
    return a


@pytest.mark.slow
def test_a_person_and_the_town_behind_are_followed_apart(alone, monkeypatch):
    bigs = [walking(t) for t in range(N)]
    frames = [shot(b, seed=i) for i, b in enumerate(bigs)]
    old = alone(frames, method="kirei")
    seen, seek = [], W.Follow.seek
    monkeypatch.setattr(W.Follow, "seek", lambda s, *a: seen.append(seek(s, *a)) or seen[-1])
    new = made(frames, method="kirei")[0]
    for t in range(1, N):
        for dx in (0, -1.7 * t):
            assert any(np.abs(s.way[:, 2] - (dx, 0)).max() < .15 and np.allclose(s.way[:, :2], np.eye(2), atol=.01) for s in seen[t])
    assert far(new, bigs) < 1.03 * far(old, bigs)


@pytest.mark.slow
def test_an_opening_mouth_is_not_taken_from_the_first_frame(alone):
    ways = [matrix(0, 1, 1.37 * t, 0) for t in range(N)]
    bigs = [moved(scene(mouth=t), M) for t, M in enumerate(ways)]
    frames = [shot(b, seed=i) for i, b in enumerate(bigs)]
    new, old = made(frames, method="kirei")[0], alone(frames, method="kirei")
    mouth = lambda pics: far([p[136:180, 70:140] for p in pics], [b[68 * U:90 * U, 35 * U:70 * U] for b in bigs])                # noqa: E731
    assert mouth(new) < 1.05 * mouth(old)


@pytest.mark.slow
def test_lines_drawn_anew_by_hand_stay_where_they_were_drawn(alone):
    def drawn(t):                                                                # 1 コマごとに、線の位置が 1 px くらい違う
        a, r = np.full((96 * U, 96 * U, 3), (240, 225, 210), np.uint8), np.random.default_rng(t)
        for i in range(7):
            at = [(int((14 + 11 * i + r.normal(0, .9)) * U), int(y * 96 * U)) for y in (.12, .4, .65, .9)]
            for p, q in zip(at, [(int(x + r.normal(0, 1.) * U), y) for x, y in at[1:]]):
                cv2.line(a, p, q, (60, 40, 50), int(1.3 * U), cv2.LINE_AA)
        return a
    bigs = [drawn(t) for t in range(N)]
    frames = [shot(b, seed=i) for i, b in enumerate(bigs)]
    assert far(made(frames, method="kirei")[0], bigs) < 1.03 * far(alone(frames, method="kirei"), bigs)


def test_going_on_from_pictures_already_made_keeps_the_same_drawing():
    ways = [matrix(0, 1, 1.37 * t, 0) for t in range(N)]
    frames = [shot(moved(scene(), M), seed=i) for i, M in enumerate(ways)]
    whole, told = made(frames)
    again = made(frames, done=lambda i: (whole[i], told[i]) if i < 3 else None)[0]
    for a, b in zip(whole, again):
        e = np.abs(np.int16(a) - np.int16(b))
        print(e.max(), e.mean())
        assert e.mean() < .3 and np.percentile(e, 99) <= 6


def test_a_moving_cutout_keeps_clear_places_clear():
    big = scene()
    on = np.zeros(big.shape[:2], np.float32)
    cv2.ellipse(on, (48 * U, int(.55 * 96 * U)), (int(.31 * 96 * U), int(.37 * 96 * U)), 0, 0, 360, 255, -1, cv2.LINE_AA)
    frames, ways = [], [matrix(0, 1, .7 * t, 0) for t in range(N)]
    for M in ways:
        a = small(moved(on, M))
        rgb = shot(moved(big, M), noise=0) * (a[..., None] > 0)
        frames.append(np.dstack([np.uint8(rgb), np.uint8(np.clip(np.rint(a), 0, 255))]))
    for p, M in zip(made(frames)[0], ways):
        a = small(moved(on, M), U // 2)
        assert p[..., 3][cv2.dilate(a, np.ones((9, 9))) == 0].max() == 0
        assert np.abs(np.float32(p[..., 3]) - a).mean() < 2.5
        rim = (p[..., 3] > 40) & (p[..., 3] < 215)
        assert np.abs(np.float32(p[..., :3])[rim] - small(moved(big, M), U // 2)[rim]).mean() < 40


def test_a_band_at_a_time_is_the_same_as_the_whole():
    r = np.random.default_rng(3)
    big = cv2.GaussianBlur(np.uint8(r.integers(0, 256, (200, 240, 4))), (0, 0), 2)
    base = W.Base(np.zeros((100, 120, 3), np.float32), big, None, None)
    bend = cv2.GaussianBlur(np.float32(r.normal(0, 3, (100, 120, 2))), (0, 0), 9)
    same = [W.Same(base, matrix(2., 1.01, .4, -.3), np.full((100, 120), .7, np.float32), bend)]
    own = np.full_like(big, 90)
    assert np.array_equal(W.lay(own, same, (120, 100), 17), W.lay(own, same, (120, 100), 1000))


def test_a_picture_turned_over_is_not_forced_onto_the_first(alone):
    bigs = [scene(hue=1), scene(hue=1)[::-1].copy()]
    frames = [shot(b, seed=i) for i, b in enumerate(bigs)]
    assert far(made(frames)[0], bigs) < 1.02 * far(alone(frames), bigs)
