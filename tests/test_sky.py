"""望遠鏡の写真の重ね（sky）：答えのある、自作の夜空で確かめる"""
import csv
import struct
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
import nightsky as N  # noqa: E402

from zrebytescale import skyfile as F  # noqa: E402
from zrebytescale import skyrun as R  # noqa: E402
from zrebytescale.cli import main  # noqa: E402
from zrebytescale.sky import SkyError, _soft, read, stack  # noqa: E402


@pytest.fixture(scope="module")
def night():
    s = N.sky(128, stars=45, pairs=4, wide=False, seed=11)
    shots = [N.look(s, i, 11, trail=i == 3, rays=4, hot=15) for i in range(10)]
    return s, shots, stack(lambda i: shots[i].photo[..., None], 10, 2, at=0)


def test_frames_are_lined_up_finer_than_a_pixel(night):
    s, shots, d = night
    c = [64, 64, 1]
    assert max(np.linalg.norm((q.move - h.move) @ c) for q, h in zip(d.seen, shots)) < .04
    assert np.ptp([q.clear / h.clear for q, h in zip(d.seen, shots)]) < .15


def test_faint_stars_are_found_and_none_is_made_up(night):
    s, shots, d = night
    x, got = s.stars, d.stars
    near = cKDTree(got[:, :2]).query(x[:, :2])[0]
    one = cKDTree(read(shots[0].photo).stars[:, :2]).query(x[:, :2])[0]
    assert (near < 1).sum() >= 1.25 * (one < 1).sum()
    assert (cKDTree(x[:, :2]).query(got[:, :2])[0] > 1.5).sum() == 0
    alone = (near < 1) & (cKDTree(x[:, :2]).query(x[:, :2], 2)[0][:, 1] > 6) & (x[:, 2] > 3000)
    assert alone.sum() >= 4 and np.median(near[alone]) < .05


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


def test_double_stars_come_apart():
    """1 枚では 1 つに見える、星の太さ（約 3 px）の 6〜7 割の近さの組"""
    s = N.sky(128, stars=0, pairs=0, wide=False, seed=4)
    at = np.float64([[x, y] for y in (24, 64, 104) for x in (24, 64, 104)])
    turn = np.arange(9) * 2 * np.pi / 9
    way = np.column_stack([np.cos(turn), np.sin(turn)]) * 1.9
    s.stars = np.vstack([np.column_stack([at, np.full(9, 6000.)]), np.column_stack([at + way, np.full(9, 4000.)]),
                         [[x + .3, y - .2, 9000.] for y in (44, 84) for x in (14, 44, 84, 114)]])          # 1 つだけの星：ぼけの形は、ここから読む
    shots = [N.look(s, i, 4, rays=3, hot=8) for i in range(12)]
    d = stack(lambda i: shots[i].photo[..., None], 12, 2, at=0)

    def apart(table):
        n = 0
        for i in range(9):
            e, j = cKDTree(table[:, :2]).query(s.stars[[i, i + 9], :2])
            n += bool(j[0] != j[1] and e.max() < .4)
        return n
    assert apart(read(shots[0].photo).stars) == 0 and apart(d.stars) >= 7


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


def test_the_base_photo_is_near_the_middle():
    """いちばんはっきり写った写真が端に寄っていても、みんなと重なる写真を基準にする"""
    s = N.sky(200, stars=70, pairs=0, wide=False, seed=41, faint=3000.)
    part = lambda i: N.look(s, i, 41, fwhm=2.4 if i == 1 else 3.2, vary=.02, rays=0, hot=0, drift=1., cloud=0.).photo[30:170, (60 if i == 1 else 10):(200 if i == 1 else 150), None]  # noqa: E731
    d = stack(part, 6, 1)
    assert d.at != 1 and all(q.move is not None for q in d.seen)


def test_a_bent_lens_is_followed():
    from zrebytescale.sky import _bend, _cubic
    r = np.random.default_rng(5)
    p = r.uniform(0, 1000, (150, 2))
    q = 2 * (p - 499.5) / 1000
    true = .4 * q * (q ** 2).sum(1, keepdims=True)                       # 端ほど外へずれる
    got = _bend(p, true + r.normal(0, .03, p.shape), np.ones(150), (1000, 1000))
    assert np.abs(_cubic(p, (1000, 1000)) @ got - true).max() < .08
    assert _bend(p, r.normal(0, .03, p.shape), np.ones(150), (1000, 1000)) is None           # 曲がっていなければ、曲げない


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
    from zrebytescale.sky import _lift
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
