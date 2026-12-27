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
