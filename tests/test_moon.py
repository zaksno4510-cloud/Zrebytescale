"""月・惑星の動画の重ね：答えの分かる自作の動画（空気のゆらぎを計算した物）で確かめる"""
import struct
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import moonvideo as V  # noqa: E402

from zrebytescale import moon as M  # noqa: E402
from zrebytescale import moonrun, proof, skyfile  # noqa: E402
from zrebytescale.cli import main  # noqa: E402

EDGE = 30


@lru_cache
def film(seeing=4., many=120, seed=3, flat=False):
    s = V.jupiter(384, seed)
    if flat:                                                             # 模様のない玉
        y, x = np.mgrid[:384, :384] - 191.5
        r = np.hypot(x, y) / 138
        s = np.float32(.8 * np.sqrt(np.clip(1 - r ** 2, 0, 1)) ** .5 * np.clip((1 - r) * 138 + .5, 0, 1))
    return V.video(s, many, seeing, light=1500, seed=seed, wide=2., nodes=4)


def lined(x, t):
    """答えに位置を合わせて、まん中だけ比べる"""
    box = np.float32(t[EDGE:-EDGE, EDGE:-EDGE])
    c = cv2.matchTemplate(np.float32(x), box, cv2.TM_CCOEFF_NORMED)
    y, q = np.unravel_index(np.argmax(c), c.shape)
    best = 1e9
    for dy in np.arange(-.6, .61, .1):
        for dx in np.arange(-.6, .61, .1):
            a = cv2.warpAffine(np.float32(x), np.float32([[1, 0, -q - dx], [0, 1, -y - dy]]), box.shape[::-1], flags=cv2.INTER_CUBIC)
            best = min(best, float(np.sqrt(np.mean((a - a.mean() - box + box.mean()) ** 2))))
    return best


def stacked(v, **k):
    return M.together(lambda i: v.frames[i][..., None], len(v.frames), **k)[0]


@pytest.mark.slow
def test_closer_to_the_truth_than_one_frame_or_the_stack():
    v = film()
    m = stacked(v, lens=0.)
    one, plain, done = (lined(a[..., 0], v.truth) for a in (m.one, m.plain, m.picture))
    assert done < .6 * plain < plain and done < .5 * one
    assert m.used == 120 and not m.left and 2 <= m.rough <= 6 and m.warp > .3


@pytest.mark.slow
def test_undoing_the_telescope_comes_closer_to_the_real_thing():
    v = film()
    air, both = (stacked(v, lens=k).picture[..., 0] for k in (0., 1.))
    assert lined(both, v.sharp) < .75 * lined(air, v.sharp)
    sky = np.median(both[:12])                                           # 黒い空に、暗い輪を作らない
    assert both.min() > sky - .003 and np.percentile(both, 99.9) < v.sharp.max() * 1.1


@pytest.mark.slow
def test_bad_air_is_read_as_bad_and_restored():
    """荒れた空（粗さ 6）を 5 と読んで、控えめに戻していた"""
    v = film(6., 100)
    m = stacked(v)
    assert 5.3 <= m.rough <= 7
    assert lined(m.picture[..., 0], v.sharp) < .62 * lined(m.plain[..., 0], v.sharp)


@pytest.mark.slow
def test_passing_clouds_are_not_turbulence():
    v = film()
    dim = np.random.default_rng(1).uniform(.7, 1, len(v.frames))
    a, b = stacked(v), M.together(lambda i: np.float32(v.frames[i][..., None] * dim[i]), len(v.frames))[0]
    assert abs(a.rough - b.rough) < .4 and abs(a.shake - b.shake) < .3


def test_the_rim_stops_undoing_too_much():
    """黒い空の中の丸い物：読んだぼけが本当より強い時だけ、戻す強さを下げる"""
    y, x = np.mgrid[:200, :200] - 99.5
    ball = np.float32(np.clip(70.5 - np.hypot(x, y), 0, 1) * .8)
    f = np.arange(72) / 100
    u, ring = f / .5, M._ring(200, 200)
    ideal = np.interp(u, M.FINE, M.IDEAL)
    true = np.maximum(M._table(3., "M", u), 1e-4)
    blurred = np.fft.irfft2(np.fft.rfft2(ball) * np.interp(ring, f, true), ball.shape)
    noise = np.float32(np.random.default_rng(0).normal(0, 2e-4, ball.shape))
    plain, trust = np.float32(blurred + noise)[..., None], np.where(f < .4, 1., 0.)
    k = [M._rim(plain, noise[..., None], f, u, ideal / np.maximum(M._table(s, "M", u), 1e-4), trust, 0., 2.) for s in (3., 5.)]
    assert k[0] >= .95 and k[1] <= .85
    assert M._rim(plain[60:140, 60:140], noise[60:140, 60:140, None], f, u, ideal / true, trust, 0., 2.) == 1       # 黒い空が無ければ、何もしない


@pytest.mark.slow
def test_ringed_planet_gets_no_dark_halo():
    s = V.saturn(320, 512, 3)
    v = V.video(s, 100, 3., light=1500, seed=4, wide=2., nodes=4)
    air, both = (M.together(lambda i: v.frames[i][..., None], 100, lens=k, entire=True)[0].picture[..., 0] for k in (0., 1.))
    assert lined(both, v.sharp) < .8 * lined(air, v.sharp)
    assert both.min() > np.median(both[:10]) - .003


@pytest.mark.slow
def test_two_halves_tell_how_fine_the_detail_is_proven():
    good, few = (stacked(film(many=n)).agreed for n in (120, 16))
    assert 0 < few < good <= 1


@pytest.mark.slow
def test_blurring_the_result_again_finds_what_was_made_up():
    v = film()
    m, d = M.together(lambda i: v.frames[i][..., None], 120)
    assert proof.share(m.off_map, 16) > .97
    y, x = np.unravel_index(np.argmax(cv2.GaussianBlur(m.plain[..., 0], (0, 0), 20)), m.plain.shape[:2])
    fake = m.picture.copy()
    yy, xx = np.mgrid[:fake.shape[0], :fake.shape[1]]
    fake[..., 0] += .15 * np.ptp(m.plain) * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / 8)
    off = M._again(fake, d["plain"], d["gap"], d["f"], d["u"], d["back"], d["trust"], d["read"], 1., 2.)
    assert m.off_map[y, x] < 1 < off[y, x]


@pytest.mark.slow
def test_nothing_is_drawn_on_a_ball_without_marks():
    v = film(flat=True)
    a = stacked(v).picture[..., 0]
    y, x = np.unravel_index(np.argmax(cv2.GaussianBlur(a, (0, 0), 20)), a.shape)
    inner = a[y - 25:y + 25, x - 25:x + 25]
    fine = inner - cv2.GaussianBlur(inner, (0, 0), 4)
    assert fine[8:-8, 8:-8].std() < .01                                  # 1 コマの雑音は .025 くらい


def test_strength_nought_is_only_the_stack():
    v = film()
    m = stacked(v, strength=0.)
    assert np.array_equal(m.picture, m.plain)


def test_strangers_are_left_out():
    v = film()
    r = np.random.default_rng(0)
    f = v.frames.copy()
    f[[5, 50]] = r.normal(.3, .05, f[:2].shape)
    m, _ = M.together(lambda i: f[i][..., None], len(f))
    assert set(m.left) == {5, 50} and m.used == 118


@pytest.mark.slow
def test_finer_grid_shows_what_coarse_pixels_hide():
    v = film(2.5, 160, 5)
    coarse = v.frames.reshape(160, 96, 2, 96, 2).mean((2, 4))
    get = lambda i: coarse[i][..., None]                                 # noqa: E731
    two = M.together(get, 160, scale=2, cut=1., lens=0.)[0].picture[..., 0]
    one = M.together(get, 160, cut=1., lens=0.)[0].picture[..., 0]
    assert two.shape == (192, 192)
    assert lined(two, v.truth) < .95 * lined(cv2.resize(one, (192, 192), interpolation=cv2.INTER_CUBIC), v.truth)


@pytest.mark.slow
def test_colour_camera_and_prism():
    v = film()
    shifted = [np.roll(v.frames, k, 1) for k in (-1, 0, 2)]              # 赤は上へ 1、青は下へ 2
    f, b = np.zeros_like(v.frames), np.array([[0, 1], [1, 2]])
    for y in range(2):
        for x in range(2):
            f[:, y::2, x::2] = shifted[b[y, x]][:, y::2, x::2]
    m, _ = M.together(lambda i: f[i][..., None], len(f), bayer=b, lens=0.)
    assert m.picture.shape == (192, 192, 3)
    assert abs(m.off[0][1] + 1) < .15 and abs(m.off[1][1] - 2) < .15
    for c in range(3):
        assert lined(m.picture[..., c], v.truth) < .8 * lined(m.plain[..., c], v.truth)


def ser(path, f, colour=0):
    n, h, w = f.shape
    path.write_bytes(b"LUCAM-RECORDER" + struct.pack("<7i", 0, colour, 0, w, h, 16, n) + b"\0" * 136 + f.astype("<u2").tobytes())


@pytest.mark.slow
def test_command_reads_ser_fits_avi_and_folders(tmp_path, capsys):
    v = film()
    f = np.uint16(np.clip(v.frames[:40] * 40000 + 1000, 0, 65535))
    ser(tmp_path / "a.ser", f)
    assert (tmp_path / "a.ser").stat().st_size == 178 + f.nbytes
    skyfile.write_fits(tmp_path / "b.fits", f[0])
    film_ = cv2.VideoWriter(str(tmp_path / "c.avi"), cv2.VideoWriter_fourcc(*"FFV1"), 25, (192, 192))
    (tmp_path / "d").mkdir()
    for i, a in enumerate(f):
        film_.write(cv2.cvtColor(np.uint8(a >> 8), cv2.COLOR_GRAY2BGR))
        cv2.imwrite(str(tmp_path / "d" / f"{i}.png"), a)
    film_.release()
    pics = []
    for name in ("a.ser", "c.avi", "d"):
        out = tmp_path / f"out_{name[0]}.fits"
        assert main(["moon", str(tmp_path / name), "-o", str(out), "--fratio", "20", "--pixel", "5.5"]) == 0
        assert "40/40 コマ" in capsys.readouterr().out
        assert out.with_name(f"{out.stem}_重ねただけ.fits").exists() and out.with_name(f"{out.stem}_一番よい1コマ.fits").exists()
        pics.append(skyfile.opened(out).at(0)[..., 0])
    assert np.array_equal(pics[0], pics[2])
    assert np.abs(pics[1] - pics[0] / 256).max() < 6


def test_film_goes_back_to_the_same_frame(tmp_path):
    r = np.random.default_rng(1).integers(0, 255, (6, 64, 64, 3), np.uint8)
    w = cv2.VideoWriter(str(tmp_path / "a.avi"), cv2.VideoWriter_fourcc(*"FFV1"), 25, (64, 64))
    for a in r:
        w.write(a)
    w.release()
    p = skyfile.opened(tmp_path / "a.avi", True)
    assert p.many == 6 and p.size == (64, 64, 3)
    for i in (0, 3, 3, 1, 5, 0):
        assert np.array_equal(p.at(i), np.float32(r[i][..., ::-1]))
    with pytest.raises(skyfile.SkyFileError):
        skyfile.opened(tmp_path / "a.avi")                               # sky では動画を受け取らない


@pytest.mark.slow
def test_plain_words_when_it_cannot(tmp_path, capsys):
    v = film()
    ser(tmp_path / "a.ser", np.uint16(v.frames[:5] * 1000))
    assert main(["moon", str(tmp_path / "a.ser"), "-o", str(tmp_path / "o.fits")]) == 2
    assert "8 コマ以上" in capsys.readouterr().out
    assert main(["moon", str(tmp_path / "a.ser"), "-o", str(tmp_path / "o.fits"), "--pixel", "3"]) == 2
    assert "--fratio" in capsys.readouterr().out
    assert main(["moon", str(tmp_path / "なし"), "-o", str(tmp_path / "o.fits")]) == 2


def test_optics():
    assert moonrun.optics(None, None, 550) is None
    assert abs(moonrun.optics(20, 5.5, 550) - .5) < 1e-9


@pytest.mark.slow
def test_planet_in_a_wide_dark_sky_is_followed():
    v = film()
    r = np.random.default_rng(2)
    at = np.cumsum(r.integers(-9, 10, (120, 2)), 0) + (90, 150)
    at = np.clip(at, 0, (188, 308))
    wide = np.float32(r.normal(0, .005, (120, 380, 500)))
    for f, a, (y, x) in zip(wide, v.frames, at):
        f[y:y + 192, x:x + 192] += a
    m, _ = M.together(lambda i: wide[i][..., None], 120, lens=0.)
    assert m.picture.shape[0] < 300 and m.picture.shape[1] < 300         # 惑星のまわりだけになる
    assert not m.left and lined(m.picture[..., 0], v.truth) < .65 * lined(m.plain[..., 0], v.truth)
    whole, _ = M.together(lambda i: wide[i][..., None], 120, entire=True)
    assert whole.picture.shape == (380, 500, 1)
