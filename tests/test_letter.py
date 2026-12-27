"""字の描き直し（letter）：正しい字を渡すと、書体・大きさ・位置・色を絵から決めて描き直す。書体は、この計算機にある物を使う。"""
import cv2
import numpy as np
import pytest

from zrebytescale import retype as RT
from zrebytescale.cli import main

TEXT = "HELLO"


@pytest.fixture(scope="module")
def fonts():
    try:
        found = RT.fonts_in()
    except RT.RetypeError:
        pytest.skip("書体の無い計算機")
    good = [f for f in found if all(RT._has(*f, c) for c in TEXT + "RAINg")]
    names, out = set(), []
    for f in good:                                                                # 形のちがう書体を、いくつか
        g = RT._glyph(*f, "R", False, 64)
        key = tuple(np.uint8(cv2.resize(g, (8, 8), interpolation=cv2.INTER_AREA).ravel() * 8))
        if key not in names and g.sum() > 50:
            names.add(key)
            out.append(f)
    if len(out) < 3:
        pytest.skip("試すのに足りる書体が無い")
    return out[:6]


def page(font, text, size=13., at=(14., 12.), paper=(244, 240, 232), ink=(36, 30, 44), blur=.9, tall=False, side=(96, 44), turn=0.):
    """紙に字を書いて、ぼかして縮めた絵（RGB）と、その行"""
    line = RT.Line(text, tall, font, np.float64([*at, size, size, 1.05, turn, 0]), np.zeros((len(text), 2)))
    a = RT.soft(RT.ink_of(line, (0, 0), side, 8), blur * 8)
    a = cv2.resize(a, side, interpolation=cv2.INTER_AREA)[..., None]
    pic = np.float32(paper) * (1 - a) + np.float32(ink) * a
    return np.uint8(np.clip(np.rint(pic + np.random.default_rng(0).normal(0, .8, pic.shape)), 0, 255)), line


def rgba(a):
    return np.dstack([a, np.full(a.shape[:2], 255, np.uint8)])


def box_around(pic, more=2):
    y, x = np.nonzero(np.abs(pic.astype(int) - np.median(pic.reshape(-1, 3), 0)).max(2) > 40)
    return max(x.min() - more, 0), max(y.min() - more, 0), int(np.ptp(x)) + 1 + 2 * more, int(np.ptp(y)) + 1 + 2 * more


@pytest.mark.slow
@pytest.mark.parametrize("which", [0, 1, 2])
def test_font_size_place_and_colour_are_found(fonts, which):
    pic, true = page(fonts[which], TEXT, turn=.02 * which)
    got = RT.fit(pic, box_around(pic), TEXT, fonts, .9)
    assert got.fit > .985
    a, b = RT.ink_of(true, (0, 0), (96, 44), 4), RT.ink_of(got, (0, 0), (96, 44), 4)
    assert (np.abs(a - b) > .5).sum() < .12 * (a > .5).sum()                       # 描いた形が、ほぼ重なる
    if got.font == true.font:
        assert np.abs(got.ink - (36, 30, 44)).max() < 26
    assert np.abs(got.paper - (244, 240, 232)).max() < 4


@pytest.mark.slow
def test_a_wrong_text_is_told(fonts):
    pic, _ = page(fonts[0], TEXT)
    box = box_around(pic)
    right, wrong = (RT.fit(pic, box, t, fonts[:3], .9).fit for t in (TEXT, "WINGS"))
    assert right > RT.SURE > wrong


@pytest.mark.slow
def test_upright_lines_and_several_lines(fonts):
    f = fonts[0]
    pic, _ = page(f, "RAIN", 12., (50., 6.), tall=True, side=(80, 70))
    more, _ = page(f, "HELL", 12., (26., 6.), tall=True, side=(80, 70))
    pic = np.minimum(pic, more)
    big, lines = RT.redraw(rgba(pic), [(box_around(pic), "RAIN|HELL")], font=f[0])
    assert [q.text for q in lines] == ["RAIN", "HELL"] and all(q.tall and q.fit > .97 for q in lines)
    assert lines[0].p[0] > lines[1].p[0] + 15                                       # 縦書きは、右の行から


def test_only_the_letters_change(fonts):
    pic, true = page(fonts[0], TEXT, side=(110, 60))
    pic = np.ascontiguousarray(pic)
    cv2.line(pic, (2, 50), (107, 50), (200, 60, 40), 2)                            # 字の外の絵
    x, y, w, h = 8, 8, 84, 24
    out, lines = RT.redraw(rgba(pic), [((x, y, w, h), TEXT)], font=fonts[0][0])
    assert out.shape == (60, 110, 4) and np.array_equal(out[40:], rgba(pic)[40:])
    clear = RT.ink_of(true, (0, 0), (110, 60), 1)
    T = np.float32((244, 240, 232)) * (1 - clear[..., None]) + np.float32((36, 30, 44)) * clear[..., None]
    s = np.s_[8:32, 8:92]
    assert np.abs(out[s][..., :3] - T[s]).mean() < .5 * np.abs(pic[s] - T[s]).mean()      # ぼける前の字に近づく


@pytest.mark.slow
@pytest.mark.parametrize("k", [1, 3])
@pytest.mark.parametrize("ink", [(36, 30, 44), (250, 250, 250), (210, 60, 40)])
def test_letters_on_a_clear_cel(fonts, ink, k):
    """字だけの透明な絵：色だけでなく、透明度ごと描き直す（黒い字も、白い字も）"""
    pic, true = page(fonts[0], TEXT, paper=(0, 0, 0), ink=(255, 255, 255))                    # この絵の明るさを、透明度にする
    cel = np.dstack([np.full_like(pic, ink), pic[..., 0]])
    cel[pic[..., 0] < 4] = 0
    out, (line,) = RT.redraw(cel, [(box_around(pic), TEXT)], k, font=fonts[0][0])
    assert line.fit > .98 and out.shape == (44 * k, 96 * k, 4)
    T, was = 255 * RT.ink_of(true, (0, 0), (96, 44), k), np.float32(cv2.resize(cel[..., 3], (96 * k, 44 * k), interpolation=cv2.INTER_CUBIC))
    assert np.abs(out[..., 3] - T).mean() < .4 * np.abs(was - T).mean()
    full = out[..., 3] > 200
    assert full.any() and np.abs(out[full][:, :3].mean(0) - ink).max() < 12 and out[:6 * k, :, 3].max() < 8


@pytest.mark.slow
def test_letter_from_the_command(tmp_path, fonts, capsys):
    pic, true = page(fonts[1], TEXT)
    src, out = tmp_path / "a.png", tmp_path / "out" / "b.png"
    cv2.imwrite(str(src), pic[..., ::-1])
    box = ",".join(map(str, box_around(pic)))
    assert main(["letter", str(src), "-o", str(out), "--box", box, "--text", TEXT, "--scale", "3", "--font", fonts[1][0]]) == 0
    assert cv2.imread(str(out)).shape == (132, 288, 3) and "1 行を描き直しました" in capsys.readouterr().out
    for bad, why in ((["--box", box], "同じ数"), (["--box", box, "--text", "  "], "空"), ([], "指定してください"), (["--box", "0,0,30,9", "--text", TEXT], "--box を確かめて"),
                     (["--box", box, "--text", TEXT, "--font", str(tmp_path / "none")], "書体がありません")):
        assert main(["letter", str(src), "-o", str(tmp_path / "c.png"), *bad]) == 2
        assert why in capsys.readouterr().out
    assert main(["letter", str(src), "-o", str(src), "--box", box, "--text", TEXT]) == 2
