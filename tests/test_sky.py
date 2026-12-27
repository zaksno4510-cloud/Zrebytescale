"""望遠鏡の写真の重ね（sky）：答えのある、自作の夜空で確かめる"""
import csv
import struct
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
import nightsky as N  # noqa: E402

from zrebytescale import skyfile as F  # noqa: E402
from zrebytescale import skymatch as KM  # noqa: E402
from zrebytescale import skyread as KR  # noqa: E402
from zrebytescale import skyrun as R  # noqa: E402
from zrebytescale.cli import main  # noqa: E402
from zrebytescale.sky import stack  # noqa: E402
from zrebytescale.skylist import _soft  # noqa: E402
from zrebytescale.skyread import SkyError, read  # noqa: E402


@pytest.fixture(scope="module")
def night():
    s = N.sky(128, stars=45, pairs=4, wide=False, seed=11)
    shots = [N.look(s, i, 11, trail=i == 3, rays=4, hot=15) for i in range(10)]
    return s, shots, stack(lambda i: shots[i].photo[..., None], 10, 2, at=0)


@pytest.mark.slow
def test_frames_are_lined_up_finer_than_a_pixel(night):
    s, shots, d = night
    c = [64, 64, 1]
    assert max(np.linalg.norm((q.move - h.move) @ c) for q, h in zip(d.seen, shots)) < .04
    assert np.ptp([q.clear / h.clear for q, h in zip(d.seen, shots)]) < .15


@pytest.mark.slow
def test_faint_stars_are_found_and_none_is_made_up(night):
    s, shots, d = night
    x, got = s.stars, d.stars
    near = cKDTree(got[:, :2]).query(x[:, :2])[0]
    one = cKDTree(read(shots[0].photo).stars[:, :2]).query(x[:, :2])[0]
    assert (near < 1).sum() >= 1.25 * (one < 1).sum()
    assert (cKDTree(x[:, :2]).query(got[:, :2])[0] > 1.5).sum() == 0
    alone = (near < 1) & (cKDTree(x[:, :2]).query(x[:, :2], 2)[0][:, 1] > 6) & (x[:, 2] > 3000)
    assert alone.sum() >= 4 and np.median(near[alone]) < .05


@pytest.mark.slow
def test_the_said_noise_is_the_real_noise(night):
    s, _, d = night
    y, x = np.mgrid[:256, :256] / 2 - .25
    empty = np.ones((256, 256), bool)
    for a, b, f in s.stars:
        empty &= np.hypot(x - a, y - b) > (8 if f < 3000 else 16 if f < 20000 else 26)
    empty[:20] = empty[-20:] = empty[:, :20] = empty[:, -20:] = False
    flat = d.picture[..., 0]
    v = ((flat - _soft(flat, 43)) / d.error[..., 0])[empty]               # 空そのものの明るさの傾きは除いて
    z = d.score[empty]
    assert empty.sum() > 1500
    assert .8 < 1.4826 * np.median(np.abs(v - np.median(v))) < 1.25 and .7 < 1.4826 * np.median(np.abs(z - np.median(z))) < 1.3


@pytest.mark.slow
def test_double_stars_come_apart():
    """1 枚では 1 つに見える、星の太さ（約 3 px）の 6〜7 割の近さの組"""
    s = N.sky(128, stars=0, pairs=0, wide=False, seed=4)
    at = np.float64([[x, y] for y in (24, 64, 104) for x in (24, 64, 104)])
    turn = np.arange(9) * 2 * np.pi / 9
    way = np.column_stack([np.cos(turn), np.sin(turn)]) * 1.9
    s.stars = np.vstack([np.column_stack([at, np.full(9, 6000.)]), np.column_stack([at + way, np.full(9, 4000.)]),
                         [[x + .3, y - .2, 9000.] for y in (44, 84) for x in (14, 44, 84, 114)]])          # 1 つだけの星：ぼけの形は、ここから読む

    def apart(table):
        n = 0
        for i in range(9):
            e, j = cKDTree(table[:, :2]).query(s.stars[[i, i + 9], :2])
            n += bool(j[0] != j[1] and e.max() < .4)
        return n
    count = 0
    for seed in (4, 5):                                                                   # 1 回の雑音では、9 組のうち 2〜3 組は運で決まる：2 回の合計で見る
        shots = [N.look(s, i, seed, rays=3, hot=8) for i in range(12)]
        assert apart(read(shots[0].photo).stars) <= 1
        count += apart(stack(lambda i: shots[i].photo[..., None], 12, 2, at=0).stars)     # noqa: B023
    assert count >= 14


@pytest.mark.slow
def test_a_thin_ring_is_not_taken_for_broken_pixels():
    s = N.sky(96, stars=30, pairs=0, wide=False, seed=5)
    n = 96 * N.FINE
    y, x = (np.mgrid[:n, :n] + .5) / N.FINE - .5
    r = np.hypot((x - 48) / .75, y - 48)
    s.wide = np.float32(900 * np.exp(-((r - 9) / .8) ** 2) + 250 * np.exp(-(r / 2.5) ** 2))
    shots = [N.look(s, i, 5, fwhm=1.8, vary=.05, drift=2.5, rays=2, hot=10, cloud=0.) for i in range(8)]
    d = stack(lambda i: shots[i].photo[..., None], 8, 2, at=0, stars=False)
    ring = d.used[78:114, 80:112]
    assert ring.min() >= 4 and np.median(ring) >= 7
    assert d.picture[94:98, 94:98].mean() > 300 + 80                     # 輪の中の光が、消えも沈みもしない


@pytest.mark.slow
def test_broken_pixels_leave_no_trace(night):
    s, shots, d = night
    flat = d.picture[..., 0]
    far = cKDTree(s.stars[:, :2])
    at = np.random.default_rng((11, 999)).integers(0, 128, (15, 2))
    seen = [abs(flat[2 * y, 2 * x] - np.median(flat)) for y, x in at if 10 < x < 118 and 10 < y < 118 and far.query([x, y])[0] > 12]
    assert not seen or max(seen) < 8 * float(np.median(d.error))


def test_fits_goes_out_and_comes_back(tmp_path):
    a = np.float32(np.random.default_rng(0).normal(100, 5, (20, 30, 1)))
    F.write_fits(tmp_path / "a.fits", {"SCI": a, "ERR": a * 2}, {"OBJECT": "M 31's", "EXPTIME": 30.}, ["note"])
    p = F.opened(tmp_path / "a.fits")
    assert p.size == (20, 30, 1) and np.array_equal(p.at(0), a) and p.cards["OBJECT"] == "M 31's" and p.cards["EXPTIME"] == 30
    assert (tmp_path / "a.fits").stat().st_size % 2880 == 0
    (tmp_path / "cut.fits").write_bytes((tmp_path / "a.fits").read_bytes()[:4000])
    (tmp_path / "bad.fits").write_bytes(b"not fits" * 500)
    for name in ("cut.fits", "bad.fits"):
        with pytest.raises(F.SkyFileError):
            F.opened(tmp_path / name)


def test_ser_and_sixteen_bits(tmp_path):
    v = np.random.default_rng(1).integers(0, 60000, (3, 10, 12), np.uint16)
    head = b"LUCAM-RECORDER" + struct.pack("<7i", 0, 0, 0, 12, 10, 16, 3) + b"\0" * 136
    (tmp_path / "a.ser").write_bytes(head[:178] + v.tobytes())
    p = F.opened(tmp_path / "a.ser")
    assert p.many == 3 and np.array_equal(p.at(2)[..., 0], np.float32(v[2]))
    F.write_picture(tmp_path / "a.tif", np.float32(v[0]), 0, 65535)
    assert np.array_equal(F.opened(tmp_path / "a.tif").at(0)[..., 0], np.float32(v[0]))


def test_command(tmp_path, capsys):
    s = N.sky(96, stars=30, pairs=0, wide=False, seed=2)
    r = np.random.default_rng(3)
    dark, even = np.float32(r.uniform(20, 60, (96, 96))), np.float32(1 + .2 * np.sin(np.arange(96) / 15)[:, None] * np.ones(96))
    for i in range(6):
        F.write_fits(tmp_path / "空" / f"{i}.fits", N.look(s, i, 2, rays=1, hot=5).photo * even + dark, {"OBJECT": "test", "CRPIX1": 48.5, "CRPIX2": 48.5, "CDELT1": -.001, "CDELT2": .001, "CRVAL1": 10., "CRVAL2": 20.})
        F.write_fits(tmp_path / "暗い" / f"{i}.fits", dark + r.normal(0, 1, dark.shape))
        F.write_fits(tmp_path / "平ら" / f"{i}.fits", 20000 * even + r.normal(0, 60, dark.shape))
    out = tmp_path / "出力" / "空.fits"
    assert main(["sky", str(tmp_path / "空"), "-o", str(out), "--dark", str(tmp_path / "暗い"), "--flat", str(tmp_path / "平ら")]) == 0
    p = F.opened(out)
    assert p.size == (192, 192, 1) and p.cards["CRPIX1"] == 96.5 and p.cards["CDELT2"] == .0005 and p.cards["NCOMBINE"] == 6
    sides = p.at(0)[20:-20, 20:-20, 0]
    assert abs(np.median(sides[:70]) - np.median(sides[-70:])) < 25      # むらが消えている
    rows = list(csv.reader(open(tmp_path / "出力" / "空_星.csv", encoding="utf-8-sig")))
    x = np.float64([v[:2] for v in rows[1:]])
    assert len(x) >= 12 and (cKDTree(s.stars[:, :2]).query(x)[0] < 1.5).all()
    assert (tmp_path / "出力" / "空_見る用.png").exists() and (tmp_path / "出力" / "空_写真ごと.csv").exists()
    capsys.readouterr()
    assert main(["sky", str(tmp_path / "空" / "0.fits"), "-o", str(out)]) == 2
    assert main(["sky", str(tmp_path / "空"), "-o", str(tmp_path / "空" / "0.fits")]) == 2
    assert "sky:" in capsys.readouterr().out


def test_a_sky_without_stars_is_refused():
    r = np.random.default_rng(0)
    a = [np.float32(r.normal(300, 10, (80, 80, 1))) for _ in range(4)]
    with pytest.raises(SkyError):
        stack(lambda i: a[i], 4, 2)


def test_wcs_is_moved_to_the_finer_grid():
    c = R._place({"CRPIX1": 1., "CD1_1": .4, "CTYPE1": "RA---TAN", "BAYERPAT": "RGGB"}, 2)
    assert c == {"CTYPE1": "RA---TAN", "CRPIX1": 1.5, "CD1_1": .2}


@pytest.fixture(scope="module")
def coloured():
    """1 画素に 1 色だけ写るカラーカメラ（RGGB）で写した夜空。青い光は赤の 3 割"""
    s = N.sky(112, stars=40, pairs=0, wide=False, seed=9)
    y, x = np.mgrid[:112, :112]
    where = [(y % 2 == 0) & (x % 2 == 0), y % 2 != x % 2, (y % 2 == 1) & (x % 2 == 1)]
    photos = []
    for i in range(9):
        a = N.look(s, i, 9).photo
        level = np.median(a)
        r = np.random.default_rng((9, i, 1))
        b = np.zeros_like(a)
        for w, f in zip(where, (1., .6, .3)):
            b[w] = ((a - level) * f + level + r.normal(0, np.sqrt(np.maximum(a, 1) / N.GAIN) * np.sqrt(1 - f * f)))[w]
        photos.append(np.float32(b)[..., None])
    return s, photos


@pytest.mark.slow
def test_a_colour_camera_is_solved_from_its_own_pixels(coloured):
    s, photos = coloured
    d = stack(lambda i: photos[i], 9, 2, at=0, bayer="RGGB")
    assert d.picture.shape == (224, 224, 3) and d.fwhm < 4.5
    near, j = cKDTree(d.stars[:, :2]).query(s.stars[:, :2])
    bright = (near < 1) & (s.stars[:, 2] > 3000) & (cKDTree(s.stars[:, :2]).query(s.stars[:, :2], 2)[0][:, 1] > 6)
    assert bright.sum() >= 4 and np.median(near[bright]) < .15
    assert abs(np.median(d.stars[j[bright], 2] / s.stars[bright, 2]) - (1 + .6 + .3) / 3) < .07
    assert (cKDTree(s.stars[:, :2]).query(d.stars[:, :2])[0] > 1.5).sum() <= 1         # 色を補った写真では、何百個も出ていた
    x, y = np.rint(s.stars[np.argmax(s.stars[:, 2]), :2] * 2 + .5).astype(int)
    peak = d.picture[y, x] - np.median(d.picture, (0, 1))
    assert abs(peak[1] / peak[0] - .6) < .1 and abs(peak[2] / peak[0] - .3) < .1


@pytest.mark.slow
def test_command_reads_the_colour_pattern(tmp_path, coloured, capsys):
    _, photos = coloured
    for i, a in enumerate(photos[:6]):
        F.write_fits(tmp_path / "空" / f"{i}.fits", a, {"BAYERPAT": "RGGB"})
    assert F.opened(tmp_path / "空" / "0.fits").bayer == "RGGB"
    assert main(["sky", str(tmp_path / "空"), "-o", str(tmp_path / "色.fits"), "--scale", "1"]) == 0
    assert F.opened(tmp_path / "色.fits").size == (112, 112, 3)
    assert main(["sky", str(tmp_path / "空"), "-o", str(tmp_path / "白黒.fits"), "--bayer", "XYZ"]) == 2
    capsys.readouterr()


# ---- 本物の望遠鏡の写真で崩れた所（同じくせを、自作の夜空で作る）

@pytest.mark.slow
def test_stars_thinner_than_a_colour_pixel_leave_no_streaks():
    """小さなカラー望遠鏡：1 色あたりの画素より細い星。明るい星から縦横の筋が出ず、別の写真で解いても、同じ明るさ・同じ場所になる"""
    s = N.sky(160, stars=30, pairs=0, wide=False, seed=21, faint=1500., bright=150000.)
    gain = np.float32([1., .8, .6])
    y, x = np.mgrid[:160, :160]
    colour = np.where((y % 2 == 0) & (x % 2 == 0), 0, np.where((y % 2 == 1) & (x % 2 == 1), 2, 1))            # RGGB
    photos = [np.float32(N.look(s, i, 21, fwhm=1.7, rays=2, hot=0).photo * gain[colour])[..., None] for i in range(24)]
    a, b = (stack(lambda i: (photos[0], *photos[k::2])[i], 12, 1, at=0, bayer="RGGB") for k in (1, 2))        # noqa: B023
    e, j = cKDTree(b.stars[:, :2]).query(a.stars[:, :2])
    top = np.flatnonzero(e < 1)[:12]
    assert len(top) == 12 and np.median(e[top]) < .08
    assert np.median(np.abs(np.log(a.stars[top, 2] / b.stars[j[top], 2]))) < .05
    for d in (a, b):
        assert (cKDTree(s.stars[:, :2]).query(d.stars[:, :2])[0] > 1.5).sum() <= 1
        p = d.picture.mean(2)
        u, v = np.rint(s.stars[np.argmax(s.stars[:, 2]), :2]).astype(int)
        far = np.abs(np.arange(160) - u) > 14
        others = np.delete(np.arange(10, 150), np.s_[max(v - 14, 0):v + 5])
        streak = abs(np.median(p[v, far]) - np.median(p))
        assert streak < 5 * np.std([np.median(p[o, far]) for o in others]) + 1


@pytest.mark.slow
def test_an_out_of_focus_lens_leaves_no_rings():
    """ピントの少しずれたレンズ：星は丸い板のようになり、途中の細かさだけが消える。星のまわりに黒い輪や波紋を作らない"""
    from scipy.special import j1
    s = N.sky(160, stars=26, pairs=0, wide=False, seed=31, faint=3000., bright=90000.)

    def disc(fy, fx):
        z = 2 * np.pi * 2.6 * np.hypot(fy, fx) + 1e-9
        return 2 * j1(z) / z * np.exp(-2 * (np.pi * .8 * np.hypot(fy, fx)) ** 2)
    photos = [N.look(s, i, 31, rays=1, hot=0, blur=disc).photo[..., None] for i in range(10)]
    d = stack(lambda i: photos[i], 10, 1, at=0)
    p, (y, x) = d.picture[..., 0], np.mgrid[:160, :160]
    apart = cKDTree(s.stars[:, :2]).query(s.stars[:, :2], 2)[0][:, 1]
    seen = 0
    for a, b, f in s.stars[np.argsort(-s.stars[:, 2])][:12]:
        i = int(np.argmin(np.hypot(s.stars[:, 0] - a, s.stars[:, 1] - b)))
        if apart[i] < 22 or not (20 < a < 140 and 20 < b < 140):
            continue
        r = np.hypot(x - a, y - b)
        low = np.median(p[(r > 14) & (r < 19)])
        ring = np.mean(p[(r > 1.4 * d.fwhm) & (r < 1.9 * d.fwhm)]) - low
        assert abs(ring) < .015 * (p[r < 3].max() - low) + 3
        seen += 1
    assert seen >= 2
    near, j = cKDTree(d.stars[:, :2]).query(s.stars[:, :2])
    good = (near < 1) & (apart > 8)
    assert good.sum() >= 10 and np.median(np.abs(d.stars[j[good], 2] / s.stars[good, 2] - 1)) < .05


@pytest.mark.slow
def test_the_base_photo_is_near_the_middle():
    """いちばんはっきり写った写真が端に寄っていても、みんなと重なる写真を基準にする"""
    s = N.sky(200, stars=70, pairs=0, wide=False, seed=41, faint=3000.)
    part = lambda i: N.look(s, i, 41, fwhm=2.4 if i == 1 else 3.2, vary=.02, rays=0, hot=0, drift=1., cloud=0.).photo[30:170, (60 if i == 1 else 10):(200 if i == 1 else 150), None]  # noqa: E731
    d = stack(part, 6, 1)
    assert d.at != 1 and all(q.move is not None for q in d.seen)


def test_a_bent_lens_is_followed():
    from zrebytescale.skymatch import _bend, _cubic
    r = np.random.default_rng(5)
    p = r.uniform(0, 1000, (150, 2))
    q = 2 * (p - 499.5) / 1000
    true = .4 * q * (q ** 2).sum(1, keepdims=True)                       # 端ほど外へずれる
    got = _bend(p, true + r.normal(0, .03, p.shape), np.ones(150), (1000, 1000))
    assert np.abs(_cubic(p, (1000, 1000)) @ got - true).max() < .08
    assert _bend(p, r.normal(0, .03, p.shape), np.ones(150), (1000, 1000)) is None           # 曲がっていなければ、曲げない


@pytest.mark.slow
@pytest.mark.parametrize("colour", [False, True])
def test_the_middle_of_a_burnt_star_is_not_hollow(colour):
    """まん中が振り切れた星：裾から場所と明るさを読む。まん中が欠けず、まわりに暗い輪も、偽の星も出ない"""
    full = 12000. if colour else 5000.
    s = N.sky(144, stars=36, pairs=0, wide=False, seed=71, faint=3000., bright=900000.)
    y, x = np.mgrid[:144, :144]
    gain = np.float32([1., .8, .6])[np.where((y % 2 == 0) & (x % 2 == 0), 0, np.where((y % 2 == 1) & (x % 2 == 1), 2, 1))] if colour else 1.
    photos = [np.float32(N.look(s, i, 71, fwhm=1.7 if colour else 3., rays=1, hot=0).photo * gain)[..., None] for i in range(9)]
    d = stack(lambda i: photos[i], 9, 1, at=0, full=full, bayer="RGGB" if colour else None)
    p = d.picture.mean(2) - np.median(d.picture)
    near, j = cKDTree(d.stars[:, :2]).query(s.stars[:, :2])
    apart = cKDTree(s.stars[:, :2]).query(s.stars[:, :2], 2)[0][:, 1]
    r = [np.hypot(x - a, y - b) for a, b in s.stars[:, :2]]
    hole = np.array([sum((a[..., 0] >= full) & (q < 5)).sum() for q in r for a in [photos[0]]])
    burnt, clear = (hole > 0) & (apart > 10), (hole == 0) & (apart > 10) & (s.stars[:, 2] > 20000) & (near < 1)
    assert burnt.sum() >= 2 and (near[burnt] < .12).all()
    rate = d.stars[j, 2] / s.stars[:, 2]
    assert np.abs(rate[burnt] / np.median(rate[clear]) - 1).max() < .25
    for i in np.flatnonzero(burnt):
        ring = p[(r[i] > 1.2 * d.fwhm) & (r[i] < 2.2 * d.fwhm)]
        top = d.stars[j[i], 2] / (1.133 * d.fwhm ** 2)
        assert p[r[i] < 1].mean() > .7 * top and ring.min() > -.01 * top
    assert (cKDTree(s.stars[:, :2]).query(d.stars[:, :2])[0] > 1.5).sum() <= 1


def test_each_colour_has_its_own_ceiling(tmp_path):
    """緑だけ低い所で止まるカメラ。止まる高さが画素ごとに少し違っても読む。天井の無い写真では、何も言わない"""
    r = np.random.default_rng(3)
    y, x = np.mgrid[:128, :128]
    green = (y + x) % 2 == 0
    for i in range(6):
        a = 300 + r.normal(0, 8, (128, 128))
        for u, v, f in zip(r.uniform(8, 120, 40), r.uniform(8, 120, 40), np.geomspace(2000, 3e6, 40)):
            a += f / 9 * np.exp(-((x - u) ** 2 + (y - v) ** 2) / 4.5)
        soft = np.where(green, np.minimum(a, 42000 * (1 + r.normal(0, .005, a.shape))), np.minimum(a, 65535))
        F.write_fits(tmp_path / f"{i}.fits", np.float32(soft), {"BAYERPAT": "GRBG"})
        F.write_fits(tmp_path / "無い" / f"{i}.fits", np.float32(300 + (a - 300) / 300), {"BAYERPAT": "GRBG"})
    full = R._burnt([F.opened(tmp_path / f"{i}.fits") for i in range(6)], "GRBG")
    assert np.all(np.abs(full[[0, 1], [0, 1]] / 40000 - 1) < .03) and np.all(full[[0, 1], [1, 0]] == 65535)
    assert R._burnt([F.opened(tmp_path / "無い" / f"{i}.fits") for i in range(6)], "GRBG") is None


def test_only_shallow_dents_beside_bright_stars_are_filled():
    """引きすぎのへこみは、まわりの空まで戻す。ほんとうに暗い所（深い所・星から離れた所）と、傾いた明るさは、そのまま"""
    from zrebytescale.skysolve import _lift
    y, x = np.mgrid[:120, :120]
    sky = np.float32(100 + .5 * x)                                       # 傾いた明るさ（星雲）
    star = np.float64([[60, 60, 1e5]])
    top = 1e5 / (1.133 * 9)
    pic, err = sky.copy(), np.full_like(sky, 1.)
    pic[64:67, 58:63] -= .01 * top                                       # 引きすぎ
    pic[50:53, 58:63] -= .30 * top                                       # ほんとうに暗い所
    pic[100:104, 100:104] -= .01 * top                                   # 星から遠い所
    was = pic.copy()
    _lift(pic, err, star, 3., 1)
    assert np.abs(pic[64:67, 58:63] - sky[64:67, 58:63]).max() < 5 and err[65, 60] > .008 * top
    assert (pic[50:53, 58:63] < sky[50:53, 58:63] - .25 * top).all()
    assert np.array_equal(pic[100:104, 100:104], was[100:104, 100:104])
    assert (pic >= was).all() and (pic <= np.maximum(was, sky + 5)).all()


def coarse(drift, uneven, seed=0, many=24):
    """写真ごとの粗い空の地図：同じ淡い星雲＋写真ごとの傾き＋カメラのむら（いつも同じ場所）"""
    r, size = np.random.default_rng(seed), (960, 540)
    p, _ = KM._grid(np.zeros((20, 11)), size)
    mid = (np.float64(size[::-1]) - 1) / 2
    cloud = lambda q: sum(a * np.exp(-((q - c) ** 2).sum(1) / 2 / w ** 2) for a, c, w in ((6, (200, 300), 70), (4, (380, 640), 110), (-3, (260, 480), 40)))      # noqa: E731
    u = (p - mid) / max(size)
    camera = -uneven * (6 * (u - [.06, -.1]) ** 2).sum(1) + uneven * np.exp(-((u - [.2, .35]) ** 2).sum(1) / .01)
    seen = []
    for i, way in enumerate(np.cumsum(r.normal(0, .2, (many, 2)), 0)):
        M = np.column_stack([np.eye(2), np.zeros(2) if i == 0 else r.uniform(-drift, drift, 2)])
        v = .9 * (70 + cloud(p - M[:, 2])) + r.normal(0, 4) + u @ way + camera + r.normal(0, .4, len(p))
        seen.append(KR.Seen(np.float32(v.reshape(20, 11)), 20., np.zeros((0, 4)), (2., 3., 1., 0.), move=M, clear=.9 if i else 1.))
    seen[0].mesh = seen[0].mesh / .9
    return seen, size, cloud(p).reshape(20, 11), p


def evened(seen, size, true, p):
    """空の明るさの差を引いて、平均した粗い空"""
    KM.level(seen, 0, size)
    top, count = np.zeros(true.shape), np.zeros(true.shape)
    for s in seen:
        even = s.mesh - (0 if s.flat is None else s.flat)
        q = p + s.move[:, 2]
        a = (even - (s.tilt[0] + (p - s.move[:, 2]) @ s.tilt[1:] / max(size)).reshape(true.shape)) / s.clear
        ok = ((q > 0) & (q < np.float64(size[::-1]) - 1)).all(1).reshape(true.shape)
        top += ok * map_coordinates(a, [(q[:, 1] + .5) * 20 / size[0] - .5, (q[:, 0] + .5) * 11 / size[1] - .5], order=1, mode="nearest").reshape(true.shape)
        count += ok
    return top / np.maximum(count, 1)


def wrong(seen, size, true, p):
    """答えとの食い違い（平らな面の差は除く）"""
    off = (evened(seen, size, true, p) - true).ravel()
    J = np.column_stack([np.ones(len(p)), p])
    return float(np.std(off - J @ np.linalg.lstsq(J, off, rcond=None)[0]))


def test_the_cameras_own_unevenness_is_told_from_the_nebula():
    seen, *rest = coarse(150, 5.)
    assert wrong(seen, *rest) < .2 and seen[0].flat is not None                   # むら 5 の中から、淡い星雲（3〜6）だけを残す
    a, b = evened(seen[::2], *rest), evened([seen[0], *seen[1::2]], *rest)        # むらと見分けのつかない傾きは、空の側に残す：写真の組を替えても、同じ傾き
    assert np.corrcoef(a.ravel(), b.ravel())[0, 1] > .99
    seen, *rest = coarse(150, 0.)
    assert wrong(seen, *rest) < .15 and seen[0].flat is None                       # むらが無ければ、引かない
    seen, *rest = coarse(8, 5.)
    assert wrong(seen, *rest) < 2.5 and seen[0].flat is None                      # ずれが小さくて見分けられない時は、引かない（星雲を消さない）


def test_the_picture_for_eyes_shows_faint_light_and_makes_none_up():
    r, n = np.random.default_rng(3), 320
    y, x = np.mgrid[:n, :n]
    cloud = 1.2 * np.exp(-(((x - 110) / 45) ** 2 + ((y - 190) / 28) ** 2) / 2)                                             # 雑音の 1.2 倍しかない、広い光
    at = np.column_stack([r.uniform(10, n - 10, (25, 2)), r.uniform(150, 4000, 25)])
    stars = sum(f / (2 * np.pi * 1.5 ** 2) * np.exp(-((x - u) ** 2 + (y - v) ** 2) / 2 / 1.5 ** 2) for u, v, f in at)
    noise = cv2.GaussianBlur(np.float32(r.normal(size=(n, n, 3))), (0, 0), .8)
    noise /= noise.std()
    err, slope = np.ones((n, n, 3), np.float32), (x / n * 3)[..., None] * [1, .2, .5]
    a = R.calm(np.float32((cloud + stars)[..., None] + noise + 50), err, at, 1.5 * 2.3548)
    away = stars < .01
    assert np.std((a.mean(2) - cloud)[away]) < .25 * np.std(noise.mean(2)[away]) and np.corrcoef(a.mean(2)[away], cloud[away])[0, 1] > .9
    peak = np.rint(at[at[:, 2] > 1500, :2]).astype(int)
    assert np.allclose((a.mean(2) - 50 - cloud)[peak[:, 1], peak[:, 0]] / stars[peak[:, 1], peak[:, 0]], 1, atol=.05)       # 星はそのまま
    empty = R.calm(np.float32(noise + 50), err, np.zeros((0, 3)), 3.5)
    assert np.std(empty) < .15                                                                                             # 何も無い空には、何も出ない
    seen = R.look(np.float32((cloud + stars)[..., None] + slope + noise + 50), err, at, 1.5 * 2.3548).astype(float).mean(2)
    corner = seen[260:, 230:][away[260:, 230:]]
    assert np.median(seen[175:205, 90:130]) > np.median(corner) + 12                                                       # 街明かりの傾きの中でも、星雲が見える


SIDE = 144


@pytest.fixture(scope="module")
def strip():
    """横に向きを変えながら撮った写真 15 枚（5 か所 × 3 枚）。両端の写真は、まん中の写真と重ならない"""
    s = N.sky(400, stars=420, pairs=0, wide=False, seed=5)
    n = 400 * N.FINE
    y, x = (np.mgrid[:n, :n].astype(np.float32) + .5) / N.FINE - .5
    s.wide = np.float32(25 * np.exp(-(((x - 120) / 60) ** 2 + ((y - 200) / 25) ** 2) / 2))
    r = np.random.default_rng(5)
    shots = [N.part(s, [SIDE / 2 + 2 + g * 62 + r.uniform(-6, 6), 200 + r.uniform(-12, 12)], SIDE, i) for i, g in enumerate(g for g in range(5) for _ in range(3))]
    return s, shots, stack(lambda i: shots[i].photo[..., None], 15, 1, at=7, wide=True)


@pytest.mark.slow
def test_photos_that_never_meet_the_base_are_joined_through_others(strip):
    s, shots, d = strip
    assert all(q.move is not None for q in d.seen)
    alone = stack(lambda i: shots[i].photo[..., None], 15, 1, at=7)       # 省いた時：基準の写真の範囲だけ
    assert alone.picture.shape[:2] == (SIDE, SIDE) and alone.corner == (0, 0) and sum(q.move is not None for q in alone.seen) < 15
    assert d.picture.shape[1] > 2.5 * SIDE and d.picture.shape[0] < 1.4 * SIDE
    c = np.float64([(SIDE - 1) / 2] * 2)
    for q, h in zip(d.seen, shots):                                      # どの写真のまん中も、答えの場所に
        true = shots[7].move @ [*(np.linalg.inv(h.move[:, :2]) @ (c - h.move[:, 2])), 1]
        assert np.linalg.norm(np.linalg.inv(q.move[:, :2]) @ (c - q.move[:, 2]) - true) < .2


@pytest.mark.slow
def test_stars_of_a_joined_sky_are_where_they_should_be(strip):
    s, shots, d = strip
    M = shots[7].move
    true = s.stars[:, :2] @ M[:, :2].T + M[:, 2]
    far, i = cKDTree(true).query(d.stars[:, :2])
    assert (far > 1.5).sum() <= 2                                        # 無い星を作らない
    x, y = (true - d.corner).T
    h, w = d.picture.shape[:2]
    inside = (x > 6) & (y > 14) & (x < w - 7) & (y < h - 15)
    inside[inside] &= d.cover[np.rint(y[inside]).astype(int), np.rint(x[inside]).astype(int)] >= 3
    bright = inside & (s.stars[:, 2] > 2000) & (cKDTree(true).query(true, 2)[0][:, 1] > 6)
    assert bright.sum() > 25 and (cKDTree(d.stars[:, :2]).query(true[bright])[0] < .5).mean() > .95
    ok = (far < .5) & (s.stars[i, 2] > 3000)
    ratio = d.stars[ok, 2] / s.stars[i[ok], 2]
    left, right = d.stars[ok, 0] < 0, d.stars[ok, 0] > SIDE              # 基準に写っていない左右の空でも、写真の足りない端でも、明るさがそろう
    assert left.sum() > 8 and right.sum() > 8 and abs(np.median(ratio[left]) / np.median(ratio[right]) - 1) < .06
    alone = cKDTree(true).query(true, 2)[0][i[ok], 1] > 8
    assert np.ptp(np.percentile(ratio[alone], [10, 90])) < .12


@pytest.mark.slow
def test_the_joined_sky_has_no_steps_and_keeps_the_blank(strip):
    s, shots, d = strip
    assert np.isnan(d.picture[d.cover < .5]).all() and np.isfinite(d.picture[d.cover > .5]).all() and (d.used[d.cover < .5] == 0).all()
    soft = cv2.resize(s.wide, None, fx=1 / N.FINE, fy=1 / N.FINE, interpolation=cv2.INTER_AREA)
    h, w = d.picture.shape[:2]
    V = np.linalg.inv(np.vstack([shots[7].move, [0, 0, 1]]))[:2]
    V[:, 2] += V[:, :2] @ np.float64(d.corner)
    true = cv2.warpAffine(soft, V, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    sky, disc = R._apart(np.float32(d.picture), np.nan_to_num(d.error.mean(2), nan=1e9), np.column_stack([d.stars[:, :2] - d.corner, d.stars[:, 2]]), d.fwhm)
    x, y = (s.stars[:, :2] @ shots[7].move[:, :2].T + shots[7].move[:, 2] - d.corner).T
    gy, gx = np.mgrid[:h, :w]
    for a, b in zip(x[s.stars[:, 2] > 1000], y[s.stars[:, 2] > 1000]):   # 端で切れていて、表に載らない星も隠す
        disc = np.maximum(disc, np.hypot(gx - a, gy - b) < 12)
    on = np.float32((disc == 0) & (d.cover >= 2))
    mean = lambda a: cv2.GaussianBlur(np.nan_to_num(a) * on, (0, 0), 8) / np.maximum(cv2.GaussianBlur(on, (0, 0), 8), 1e-3)          # noqa: E731
    off = (mean(d.picture[..., 0]) - mean(true))[on > 0]
    y, x = np.nonzero(on)
    x, y = x / w - .5, y / w
    J = np.column_stack([np.ones(len(x)), x, y, x * x])                  # つないだ写真全体にわたる、とてもゆるい傾きと反りは、小さな写真では決まりきらない
    slow = J @ np.linalg.lstsq(J, off, rcond=None)[0]
    assert true.max() > 20 and np.std(off - slow) < 2 and np.ptp(slow) < 12
    v = R.look(d.picture, d.error, np.column_stack([d.stars[:, :2] - d.corner, d.stars[:, 2]]), d.fwhm)
    assert (v[d.cover < .5] == 0).all() and v[d.cover > .5].std() > 5


@pytest.mark.slow
def test_the_command_joins_the_sky(tmp_path, strip, capsys):
    s, shots, d = strip
    folder = tmp_path / "写真"
    folder.mkdir()
    for i in range(3, 12):
        F.write_fits(folder / f"a{i:02d}.fits", {"SCI": shots[i].photo}, {"CRPIX1": (72.5, ""), "CRPIX2": (72.5, ""), "CRVAL1": (83., ""), "CRVAL2": (5., ""), "CTYPE1": ("RA---TAN", ""), "CTYPE2": ("DEC--TAN", "")}, [])
    assert main(["sky", str(folder), "-o", str(tmp_path / "一.fits"), "--scale", "1", "--at", "4"]) == 0
    assert "--wide" in capsys.readouterr().out                           # 向きが違う写真だと知らせる
    assert main(["sky", str(folder), "-o", str(tmp_path / "広.fits"), "--scale", "1", "--at", "4", "--wide"]) == 0
    assert "--wide" not in capsys.readouterr().out
    one, wide = F.opened(tmp_path / "一.fits"), F.opened(tmp_path / "広.fits")
    assert wide.size[1] > 1.6 * one.size[1]
    rows = list(csv.reader(open(tmp_path / "広_星.csv", encoding="utf-8-sig")))[1:]
    dx = {round(float(q[2]) - float(q[0]), 2) for q in rows}
    assert len(dx) <= 2 and abs(float(wide.cards["CRPIX1"]) - 72.5 - np.mean(list(dx))) < .02          # 空の上の場所の見出しも、ずれた分だけ動く


@pytest.mark.slow
def test_a_colour_camera_joins_the_sky():
    s = N.sky(300, stars=260, pairs=0, wide=False, seed=6)
    r, y, x = np.random.default_rng(6), *np.mgrid[:SIDE, :SIDE]
    where, photos, shots = [(y % 2 == 0) & (x % 2 == 0), y % 2 != x % 2, (y % 2 == 1) & (x % 2 == 1)], [], []
    for i in range(12):
        h = N.part(s, [74 + i // 4 * 75 + r.uniform(-8, 8), 150 + r.uniform(-8, 8)], SIDE, i, fwhm=4.)
        a, level = h.photo, np.median(h.photo)
        photos.append(np.float32(sum(w * ((a - level) * f + level) for w, f in zip(where, (1., .6, .3))))[..., None])
        shots.append(h)
    d = stack(lambda i: photos[i], 12, 1, at=5, bayer="RGGB", wide=True)
    M = shots[5].move
    true = s.stars[:, :2] @ M[:, :2].T + M[:, 2]
    far, i = cKDTree(true).query(d.stars[:, :2])
    assert all(q.move is not None for q in d.seen) and d.picture.shape[2] == 3 and d.picture.shape[1] > 1.7 * SIDE
    assert (far > 2).sum() <= 2 and np.median(far[s.stars[i, 2] > 3000]) < .15
