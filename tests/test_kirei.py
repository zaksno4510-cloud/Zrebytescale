"""きれいモード（kirei）：ぼけ・にじんだ色・字を直して、描き上げる。素材は、ここで描いた物だけ。"""
import json

import cv2
import numpy as np
import pytest

from zrebytescale import clear as CL
from zrebytescale import inking as IK
from zrebytescale import kirei as KR
from zrebytescale import lettering as LT
from zrebytescale.cli import main

U = 8                                                    # 答えの絵を描く細かさ（入力の 1 px の何倍か）


def scene(side=112):
    """セル塗りの顔らしい物：平らな塗り、細い線、太い線、なだらかなほお。U 倍の細かさ（RGB）"""
    n = side * U
    a = np.full((n, n, 3), (150, 200, 232), np.uint8)
    p = lambda *q: tuple(int(v * n) for v in q)                                                      # noqa: E731
    cv2.ellipse(a, p(.5, .55), p(.3, .36), 0, 0, 360, (250, 222, 205), -1, cv2.LINE_AA)
    y, x = np.mgrid[:n, :n].astype(np.float32) / n
    for cx in (.33, .67):                                                                             # ほおの赤み
        w = .5 * np.exp(-((x - cx) ** 2 + (y - .68) ** 2) / (2 * .05 ** 2))[..., None]
        a = np.uint8(np.rint(a * (1 - w) + np.float32((246, 150, 140)) * w))
    a = np.ascontiguousarray(a)
    cv2.ellipse(a, p(.5, .55), p(.3, .36), 0, 0, 360, (60, 34, 40), int(1.3 * U), cv2.LINE_AA)
    for i, t in enumerate(np.linspace(-.24, .24, 9)):                                                 # 髪の細い線
        cv2.line(a, p(.5 + t, .2), p(.5 + 1.3 * t, .42), (90, 50, 40), int((.7 + .1 * (i % 3)) * U), cv2.LINE_AA)
    for cx in (.39, .61):
        cv2.ellipse(a, p(cx, .55), p(.05, .07), 0, 0, 360, (70, 90, 190), -1, cv2.LINE_AA)
        cv2.circle(a, p(cx - .015, .53), int(.014 * n), (255, 255, 255), -1, cv2.LINE_AA)
    cv2.line(a, p(.44, .78), p(.56, .78), (170, 70, 80), int(1.1 * U), cv2.LINE_AA)
    return a


def made(big, k):
    """k 倍の大きさの、答えの絵"""
    m = U // k
    return cv2.resize(big, None, fx=1 / m, fy=1 / m, interpolation=cv2.INTER_AREA)


def spoiled(big, blur=0., bleed=0., noise=0., seed=0):
    a = cv2.GaussianBlur(np.float32(big), (0, 0), blur * U) if blur else np.float32(big)
    if bleed:
        q, c = CL.ycc(a), CL.ycc(cv2.GaussianBlur(np.float32(big), (0, 0), bleed * U))
        a = CL.rgb(np.dstack([q[..., 0], c[..., 1:]]))
    a = made(a, 1)
    return np.uint8(np.clip(np.rint(a + np.random.default_rng(seed).normal(0, noise, a.shape)), 0, 255))


def rgba(a):
    return np.dstack([a, np.full(a.shape[:2], 255, np.uint8)])


def db(a, b, where=None):
    e = (np.float32(a[..., :3]) - np.float32(b[..., :3])) ** 2
    return float(10 * np.log10(255 ** 2 / max(float((e if where is None else e[where]).mean()), 1e-9)))


def rims(T):
    y = np.float32(T) @ CL.LUMA
    return cv2.dilate(np.float32(np.hypot(cv2.Sobel(y, 5, 1, 0), cv2.Sobel(y, 5, 0, 1)) / 8 > 8), np.ones((5, 5))) > 0


@pytest.fixture(scope="module")
def big():
    return scene()


@pytest.fixture(scope="module")
def blurred(big):
    f = spoiled(big, .9)
    return f, KR.enlarge(rgba(f), (448, 448))


def test_blur_is_undone(big, blurred):
    f, (X, told) = blurred
    T = made(big, 4)
    plain = cv2.resize(f, (448, 448), interpolation=cv2.INTER_CUBIC)
    e = rims(T)
    assert .6 < told["blur"] < 1.25
    assert db(X, T, e) > db(plain, T, e) + 2.5
    assert X.shape == (448, 448, 4) and (X[..., 3] == 255).all()


def test_soft_shading_stays_soft(big, blurred):
    """ほおの赤みのような、なだらかな変化は、段にも平らにもならない（透明感）"""
    X, T = np.float32(blurred[1][0][..., :3]), np.float32(made(big, 4))
    y, x = np.mgrid[:448, :448] / 448
    cheek = (x - .33) ** 2 + (y - .68) ** 2 < .05 ** 2
    assert np.abs(X - T)[cheek].mean() < 2.5
    step = np.abs(np.diff(X @ CL.LUMA, axis=1))[:, :-1][cheek[:, :-2]]
    assert step.max() < 4


def test_thin_lines_are_dark_again(big, blurred):
    f, (X, _) = blurred
    T, row = np.float32(made(big, 4)) @ CL.LUMA, slice(110, 180)
    plain = np.float32(cv2.resize(f, (448, 448), interpolation=cv2.INTER_CUBIC)) @ CL.LUMA
    low = lambda a: np.sort(a[row, 100:350], 1)[:, :8].mean()                                        # noqa: E731
    X = np.float32(X[..., :3]) @ CL.LUMA
    assert low(X) < low(plain) - 15 and abs(low(X) - low(T)) < 20                                    # 薄すぎても、黒すぎてもいけない


@pytest.mark.slow
def test_bled_colours_come_back_to_the_lines(big):
    f, T = spoiled(big, .5, 2.2, .5), np.float32(made(big, 2))
    X, told = KR.enlarge(rgba(f), (224, 224))
    assert abs(told["bleed"] - 2.25) < .4 and told["blur"] < .8                    # 明るさはそのまま、色だけがにじんでいると読む
    c = lambda a: CL.ycc(np.float32(a[..., :3]))[..., 1:]                                            # noqa: E731
    miss = lambda a: float(((c(a) - c(T)) ** 2).mean())                                              # noqa: E731
    assert miss(X) < .45 * miss(cv2.resize(f, (224, 224), interpolation=cv2.INTER_CUBIC))
    assert CL.read(np.float32(spoiled(big, .5, 0, .5))).bleed < .9                 # にじんでいない絵を、にじんでいると読まない


def test_lines_solved_harder_do_not_spoil_the_colours(big):
    """線のそばだけの、二度目の解き直しは、明るさを答えに近づける。色は、少なくとも悪くしない"""
    f, T = np.float32(spoiled(big, 1., noise=1.)), CL.ycc(np.float32(made(big, 2)))
    dirt = CL.read(f)
    off = [((CL.ycc(X) - T) ** 2)[16:-16, 16:-16].mean((0, 1)) for X in (CL.solve(f, dirt), CL.firmer(f, dirt, CL.solve(f, dirt)))]
    assert off[1][0] < .9 * off[0][0] and off[1][1:].sum() < 1.02 * off[0][1:].sum()


def test_same_size_only_mends(big):
    f, T = spoiled(big, .8), made(big, 1)
    X, _ = KR.enlarge(rgba(f), (112, 112))
    assert X.shape == (112, 112, 4)
    assert db(X, T, rims(T)) > db(f, T, rims(T)) + 1.5


def test_flat_paint_is_left_flat():
    a = np.full((60, 80, 4), (90, 140, 200, 255), np.uint8)
    X, _ = KR.enlarge(a, (240, 180))
    assert np.abs(X.astype(int) - (90, 140, 200, 255)).max() <= 1


@pytest.mark.parametrize("how", [cv2.INTER_CUBIC, cv2.INTER_LINEAR])
def test_stretched_picture_is_found_out(big, how):
    f = spoiled(big, .3)
    assert KR.stretch_of(f) == 1
    wide = cv2.resize(f, None, fx=2, fy=2, interpolation=how)
    assert KR.stretch_of(wide) == 2
    X, told = KR.enlarge(rgba(wide), (448, 448))
    assert told["stretched"] == 2 and X.shape == (448, 448, 4)


@pytest.mark.slow
def test_heavy_blur_is_solved_on_a_smaller_picture(big):
    from zrebytescale.draw.enlargefolder import decide
    assert KR.decide(rgba(spoiled(big, .8, noise=1.))).wide == 1
    row = [rgba(spoiled(big, 3., noise=1., seed=i)) for i in range(3)]
    way = decide(row, 2, "kirei").more                                            # 連番は、どのコマも同じだけ縮めて解く
    assert way.wide == 2 and abs(way.dirt.blur * way.wide - 3) < .5
    X, told = KR.enlarge(row[0], (224, 224), way=way)
    assert told["wide"] == 2 and abs(told["blur"] - 3) < .5                       # 伝えるぼけは、もとの大きさの px
    true = made(big, 2)
    edge = cv2.dilate(np.uint8(cv2.Canny(true, 60, 120) > 0), np.ones((5, 5), np.uint8)) > 0
    plain, near = (KR.enlarge(row[0], (224, 224), way=KR.decide(row[0], wide=1))[0], cv2.resize(row[0], (224, 224), interpolation=cv2.INTER_CUBIC))
    print(db(X, true, edge), db(plain, true, edge), db(near, true, edge))
    assert db(X, true, edge) > max(db(plain, true, edge) + .2, db(near, true, edge) + .8)


@pytest.mark.slow
def test_tiles_leave_no_seams(big, monkeypatch):
    f = rgba(spoiled(big, .7))
    one = KR.enlarge(f, (224, 224), text=False)[0]
    monkeypatch.setattr(KR, "TILE", 40)
    many = KR.enlarge(f, (224, 224), text=False, threads=3)[0]
    assert np.abs(one.astype(int) - many).mean() < .25 and np.quantile(np.abs(one.astype(int) - many), .999) <= 6


@pytest.mark.slow
def test_threads_do_not_change_the_picture(big):
    f = rgba(spoiled(big, .7))
    assert np.array_equal(KR.enlarge(f, (224, 224), threads=1)[0], KR.enlarge(f, (224, 224), threads=4)[0])


def test_cut_out_picture_keeps_its_edge():
    a = np.zeros((64, 64, 4), np.uint8)
    cv2.circle(a, (32, 32), 20, (230, 90, 70, 255), -1, cv2.LINE_AA)
    a[a[..., 3] == 0] = (0, 255, 0, 0)                                            # 見えない所の色は、ふちに混ざらない
    X, _ = KR.enlarge(a, (256, 256))
    assert X[128, 128, 3] == 255 and X[4, 4, 3] == 0
    y, x = np.mgrid[:256, :256]
    inside = (np.hypot(x - 129.5, y - 129.5) < 77)
    assert (X[..., 3][inside] >= 250).all() and (X[..., 3][np.hypot(x - 129.5, y - 129.5) > 88] <= 2).all()
    veil = np.full((40, 40, 4), (200, 200, 220, 90), np.uint8)                     # うすい幕は、うすいまま
    assert np.abs(KR.enlarge(veil, (80, 80))[0][..., 3].astype(int) - 90).max() <= 1
    assert np.abs(X[inside][:, :3].astype(int) - (230, 90, 70)).max() < 14


@pytest.mark.parametrize("w,h,k", [(1, 1, 8), (3, 5, 4), (9, 120, 3), (31, 33, 1), (40, 24, 6.5)])
def test_any_size(w, h, k):
    a = rgba(np.random.default_rng(w).integers(0, 256, (h, w, 3), np.uint8))
    size = (max(1, round(w * k)), max(1, round(h * k)))
    assert KR.enlarge(a, size)[0].shape == (size[1], size[0], 4)


def test_solving_is_exact():
    """波の上の解き方が、行列で解いた答えと同じになる"""
    r = np.random.default_rng(3)
    h, w, k, blur, noise = 6, 8, 2, .7, 1.3
    f, more = r.normal(0, 1, (h, w, 1)).astype(np.float32), r.normal(0, 1, (h * k, w * k, 1)).astype(np.float32)
    S = CL.Wave(f, k, (blur,), (noise,))
    fy, fx = np.fft.fftfreq(h * k)[:, None] * k, np.fft.fftfreq(w * k)[None] * k
    A = CL._box(fy, k) * CL._box(fx, k) * np.exp(2j * np.pi * (fy + fx) * .25 - 2 * np.pi ** 2 * blur ** 2 * (fy ** 2 + fx ** 2))
    M = np.stack([np.fft.ifft2(np.fft.fft2(e.reshape(h * k, w * k)) * A).real[::k, ::k].ravel() for e in np.eye(h * w * k * k)], 1)
    D = np.stack([np.fft.ifft2(np.fft.fft2(e.reshape(h * k, w * k)) * (4 - 2 * np.cos(2 * np.pi * fy / k) - 2 * np.cos(2 * np.pi * fx / k))).real.ravel() for e in np.eye(h * w * k * k)], 1)
    want = np.linalg.solve(M.T @ M / noise ** 2 + .5 * D + .1 * np.eye(len(D)), M.T @ f.ravel() / noise ** 2 + more.ravel())
    assert np.abs(S.solve(.5 * S.D + .1, more).ravel() - want).max() < 1e-2


def text_scene(side=132, high=11):
    """白い紙に、細い線の字らしい物を並べた絵（U 倍）"""
    a = np.full((side * U, side * U, 3), (252, 251, 250), np.uint8)
    for j in range(5):
        cv2.putText(a, "RESTAKHN"[j % 3:], (10 * U, int((28 + j * 20) * U)), cv2.FONT_HERSHEY_SIMPLEX, high * U / 22, (32, 26, 34), int(1.1 * U), cv2.LINE_AA)
    return a


@pytest.mark.slow
def test_small_lettering_is_found_and_helped():
    page = text_scene()
    f, T = spoiled(page, .9), made(page, 4)
    size = T.shape[1::-1]
    X, told = KR.enlarge(rgba(f), size)
    plain, none = KR.enlarge(rgba(f), size, text=False)
    assert told.get("lettering", 0) > .05 and "lettering" not in none
    assert db(X, T) > db(plain, T) + .1


def test_no_lettering_in_a_picture_without_any(big):
    f = np.float32(spoiled(big, .6))
    d = CL.read(f)
    assert LT.find(CL.solve(f, d), d.blur, d.noise) is None


def test_lines_keep_the_ink(big):
    """線入れは、線を細く濃くするだけ：インクの量は変えない"""
    a = np.full((96, 96, 3), 230, np.float32)
    cv2.line(a, (10, 50), (86, 44), (120, 110, 115), 5, cv2.LINE_AA)
    a = CL.soft(a, 1.6)
    b = IK.lines(a, IK.Flow(a, 4), ink=20.)
    s = np.s_[20:76, 24:72]
    before, after = (230 - a[s] @ CL.LUMA), (230 - b[s] @ CL.LUMA)
    assert after.max() > 1.15 * before.max() and abs(after.sum() / before.sum() - 1) < .03


# ---- 命令から

@pytest.mark.slow
def test_folder_and_crop(tmp_path, big, capsys):
    f = spoiled(big, .8)
    cv2.imwrite(str(tmp_path / "a.png"), f[..., ::-1])
    (tmp_path / "in").mkdir()
    (tmp_path / "a.png").rename(tmp_path / "in" / "a.png")
    assert main(["folder", str(tmp_path / "in"), "-o", str(tmp_path / "out"), "--method", "kirei", "--scale", "2"]) == 0
    got = cv2.imread(str(tmp_path / "out" / "a.png"))
    assert got.shape == (224, 224, 3)
    row = json.loads((tmp_path / "out" / "_拡大の記録.json").read_text(encoding="utf-8"))["pictures"]["a.png"]
    assert row["way"] == "kirei" and row["blur"] > .4
    assert main(["folder", str(tmp_path / "in"), "-o", str(tmp_path / "same"), "--method", "kirei", "--same-size"]) == 0
    assert cv2.imread(str(tmp_path / "same" / "a.png")).shape == (112, 112, 3)
    assert main(["crop", str(tmp_path / "in" / "a.png"), "-o", str(tmp_path / "c.png"), "--box", "30,30,50,40", "--scale", "2", "--method", "kirei"]) == 0
    cut = cv2.imread(str(tmp_path / "c.png"))
    assert cut.shape == (80, 100, 3)
    assert np.abs(cut.astype(int) - got[60:140, 60:160]).mean() < 1.5             # 全体を描いてから切ったのと、ほぼ同じ絵
    capsys.readouterr()
    assert main(["folder", str(tmp_path / "in"), "-o", str(tmp_path / "no"), "--method", "kirei", "--thick", "1"]) == 1
    assert "自分で決めます" in capsys.readouterr().out


def windows(line=1., rim=False, side=120):
    """壁の窓：細い枠線（line：入力の px）と平らな塗り。U 倍の細かさ。rim：枠の外側に、本物の明るい線を引く"""
    a = np.full((side * U, side * U, 3), (196, 188, 170), np.uint8)
    r, n = np.random.default_rng(3), int(line * U)
    for i in range(3):
        for j in range(3):
            x, y = (64 + 300 * k + int(r.integers(0, 40)) for k in (i, j))
            w, h = (int(v) for v in r.integers(150, 200, 2))
            if rim:
                cv2.rectangle(a, (x - 2 * n, y - 2 * n), (x + w + 2 * n, y + h + 2 * n), (252, 250, 246), -1)
            cv2.rectangle(a, (x - n, y - n), (x + w + n, y + h + n), (42, 30, 42), -1)
            cv2.rectangle(a, (x, y), (x + w, y + h), tuple(int(v) for v in r.integers(90, 230, 3)), -1)
    return a


def test_no_glow_beside_thin_outlines():
    big = windows()
    T, X = made(big, 4), KR.enlarge(rgba(spoiled(big, .6, 0, 1.)), (480, 480))[0][..., :3]
    y, t = np.float32(X) @ CL.LUMA, np.float32(T) @ CL.LUMA
    near = np.ones((9, 9), np.uint8)
    assert (y - cv2.dilate(t, near) > 12).mean() < .02                             # 答えの近くのどこよりも明るい所（光り）。証拠（clear.Proof）が無いと .037
    assert (cv2.erode(t, near) - y > 12).mean() < .012


def test_real_light_lines_stay():
    big = windows(rim=True)
    f, T = spoiled(big, .6, 0, 1.), made(big, 4)
    y = np.float32(KR.enlarge(rgba(f), (480, 480))[0][..., :3]) @ CL.LUMA
    light = cv2.erode(np.uint8(np.float32(T) @ CL.LUMA > 240), np.ones((3, 3), np.uint8)) > 0
    plain = np.float32(cv2.resize(f, (480, 480), interpolation=cv2.INTER_CUBIC)) @ CL.LUMA
    assert light.sum() > 1000 and np.median(y[light]) > max(230, np.median(plain[light]) + 40)


def test_jpeg_is_told_from_straight_lines():
    from zrebytescale.diagnose import BLOCKS, blocks_of
    f = spoiled(windows(), .6, 0, 1.)
    j = cv2.imdecode(cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 55])[1], cv2.IMREAD_COLOR)
    assert blocks_of(f) < BLOCKS / 2 and blocks_of(j) > BLOCKS * 1.5


def _blotted(a, much, seed=3):
    r, Y = np.random.default_rng(seed), CL.ycc(a)
    for i in (1, 2):
        q = CL.soft(np.float32(r.normal(0, 1, a.shape[:2])), CL.SPOT)
        Y[..., i] += q / q.std() * much
    return np.clip(CL.rgb(Y), 0, 255)


def test_blots_are_told_from_fine_coloured_detail(big):
    r, town = np.random.default_rng(0), np.full((768, 768, 3), 120, np.float32)
    for _ in range(5200):                                                         # 画面ぜんぶが、色の少しずつ違う、小さな窓や瓦
        x, y, w, h = *r.integers(0, 768, 2), *r.integers(5, 26, 2)
        town[y:y + h, x:x + w] = np.clip(r.integers(40, 220) + r.normal(0, 10, 3), 0, 255)
    town = CL.read(cv2.resize(town, (192, 192), interpolation=cv2.INTER_AREA))
    assert town.blots == 0 and town.bleed < town.blur + .5 and town.noise < 3, "細かい絵柄の色を、まだらと読み違えて薄めない"
    small = spoiled(big, .6)
    assert CL.read(small).blots == 0
    assert 2.5 < CL.read(_blotted(np.float32(small), 5)).blots < 10


@pytest.mark.slow
def test_half_sized_colour_of_a_film_leaves_no_stripes(big):
    """動画の色は半分の細かさで、2×2 px ずつ同じ値のまま渡される。その段々を、くっきりさせない"""
    a = spoiled(big, .8)
    film = cv2.cvtColor(cv2.cvtColor(a, cv2.COLOR_RGB2YUV_I420), cv2.COLOR_YUV2RGB_I420)
    assert not CL.read(a).paired and CL.read(film).paired and CL.read(film[1:, 1:]).paired
    assert not any(CL.read(q).paired for q in (cv2.GaussianBlur(a, (0, 0), 1.5), np.repeat(a[..., :1], 3, 2)))
    T = made(big, 2)

    def colour(q):
        """(色のずれ, 行ったり来たりの多さ)"""
        c, t = CL.ycc(q[..., :3])[..., 1:], CL.ycc(T)[..., 1:]
        return float(np.sqrt(((c - t) ** 2).mean())), float(np.abs(c[:, 2:] - 2 * c[:, 1:-1] + c[:, :-2]).mean() / np.abs(c[:, 1:] - c[:, :-1]).mean())
    out, how = KR.enlarge(rgba(film), T.shape[1::-1])
    raw, _ = KR.enlarge(rgba(film), T.shape[1::-1], way=KR.Way(CL.replace(CL.read(film), paired=0., bleed=.8)))              # 知らずに解くと
    plain = cv2.resize(film, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    assert CL.read(film).noise >= CL.MOVIE > CL.read(a).noise, "圧縮の狂いは、平らな所には出ないので、読みに足す"
    assert how["paired"] and colour(out)[0] < .9 * colour(plain)[0] and colour(out)[0] < .65 * colour(raw)[0] and colour(out)[1] < .85 * colour(raw)[1]


@pytest.mark.slow
def test_errors_of_a_compressed_film_are_not_sharpened(big):
    """圧縮は、線や縁のそばの値を狂わせる。それを絵の情報と信じて鋭くすると、白いふちやざらつきになる"""
    a = cv2.imdecode(cv2.imencode(".png", spoiled(big, .8))[1], 1)
    a = cv2.imdecode(cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, 75])[1], 1)
    a = cv2.bilateralFilter(a, 5, 6, 2)                                           # 動画の後始末（ます目の跡と、平らな所のざらつきは、ならされて消える）
    film = cv2.cvtColor(cv2.cvtColor(a, cv2.COLOR_RGB2YUV_I420), cv2.COLOR_YUV2RGB_I420)
    T, way = np.float32(made(big, 2)), KR.decide(film)
    near = np.ones((5, 5), np.uint8)

    def over(q):
        """正解のまわりの、いちばん明るい所・暗い所をこえた量"""
        q = np.float32(q[..., :3])
        return float(np.sqrt((np.maximum(np.maximum(q - cv2.dilate(T, near), cv2.erode(T, near) - q), 0) ** 2).mean()))
    new, _ = KR.enlarge(rgba(film), T.shape[1::-1], way=way)
    old, _ = KR.enlarge(rgba(film), T.shape[1::-1], way=CL.replace(way, dirt=CL.replace(way.dirt, noise=CL.QUIET, fine=.7 * CL.QUIET)))
    assert way.dirt.paired and over(new) < .9 * over(old)
    assert np.square(np.float32(new[..., :3]) - T).mean() < np.square(np.float32(old[..., :3]) - T).mean()


@pytest.mark.parametrize("blur, low, high", [(0, .1, .24), (.3, .2, .36), (.45, .38, .55), (.6, .52, .7), (1., .84, 1.08)])
def test_how_blurred_a_drawing_is_comes_out_of_the_drawing_itself(blur, low, high):
    """ぼけを .1 px 大きく読み違えるだけで、輪郭の近さが 4 dB 落ちる（小さく読み違えた時は、その半分ほど）"""
    assert low <= CL.read(spoiled(scene(80), blur)).blur <= high


@pytest.mark.parametrize("draw", [lambda: windows(), lambda: windows(rim=True), lambda: text_scene()])
def test_thin_lines_do_not_pass_for_sharp_edges(draw):
    """細い線の縁は、ぼけても一気に変わる。塗りの境と同じ物差しで測ると、ぼけた線画を「ぼけていない」と読み違える"""
    assert CL.read(spoiled(draw(), 0)).blur < .25 and .48 <= CL.read(spoiled(draw(), .6)).blur <= .68


@pytest.mark.slow
def test_a_sharp_drawing_grows_and_grows_again_without_wearing_down():
    """ぼけの無い絵：一度に 4 倍しても、2 倍を 2 回重ねても、補間よりずっと答えに近いまま"""
    big = scene(80)
    f, T = spoiled(big), made(big, 4)
    g = np.hypot(*np.gradient(np.float32(T).mean(2)))
    edge = cv2.dilate(np.uint8(g > np.quantile(g, .93)), np.ones((3, 3), np.uint8)) > 0
    once = KR.enlarge(rgba(f), (320, 320))[0]
    twice = KR.enlarge(KR.enlarge(rgba(f), (160, 160))[0], (320, 320))[0]
    plain = db(cv2.resize(f, (320, 320), interpolation=cv2.INTER_CUBIC), T, edge)
    assert db(once, T, edge) > plain + 4.5 and db(twice, T, edge) > plain + 3.2
