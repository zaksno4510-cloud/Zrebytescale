"""絵のファイルに付ける印：このソフトで大きくした絵を、もう一度大きくする時に知らせるため"""
import numpy as np
import pytest
from PIL import Image

from zrebytescale import camrun
from zrebytescale.cli import main
from zrebytescale.draw import picfile as PF


@pytest.mark.parametrize("suffix", PF.MARKED)
def test_the_mark_is_read_back_and_leaves_the_picture_alone(tmp_path, suffix):
    a = np.uint8(np.random.default_rng(0).integers(0, 255, (9, 12, 3)))
    PF.write(tmp_path / f"plain{suffix}", a)
    PF.write(tmp_path / f"grown{suffix}", a, PF.Info(grown=2.5, note="説明"))
    plain, grown = PF.read(tmp_path / f"plain{suffix}"), PF.read(tmp_path / f"grown{suffix}")
    assert (plain[1].grown, grown[1].grown) == (1, 2.5) and np.array_equal(plain[0], grown[0])


def test_other_programs_and_broken_marks_mean_nothing(tmp_path):
    for k, said in enumerate(("GIMP 3.0", PF.GROWN + "x", PF.GROWN + "0.5x")):
        e = Image.Exif()
        e[305] = said
        Image.new("RGB", (4, 4)).save(tmp_path / f"{k}.png", exif=e)
        assert PF.read(tmp_path / f"{k}.png")[1].grown == 1


def test_enlarging_twice_is_told_and_same_size_is_not_marked(tmp_path, capsys):
    a = np.zeros((24, 30, 3), np.uint8) + np.uint8(np.linspace(40, 200, 30))[None, :, None]
    PF.write(tmp_path / "a.png", a)
    run = lambda src, to, *more: main(["folder", str(src), "-o", str(tmp_path / to), *more])                # noqa: E731
    assert run(tmp_path / "a.png", "one", "--scale", "2") == 0 and "もう大きくしてある" not in capsys.readouterr().out
    assert run(tmp_path / "one" / "a.png", "two", "--scale", "2") == 0 and "もう大きくしてある絵が 1 枚" in capsys.readouterr().out
    assert PF.read(tmp_path / "two" / "a.png")[1].grown == 4
    assert run(tmp_path / "a.png", "same", "--same-size") == 0 and PF.read(tmp_path / "same" / "a.png")[1].grown == 1
    assert main(["crop", str(tmp_path / "one" / "a.png"), "-o", str(tmp_path / "c.png"), "--box", "4,4,20,16", "--scale", "2"]) == 0
    assert "大きくする前の絵から" in capsys.readouterr().out


@pytest.mark.parametrize("suffix", camrun.OUT)
def test_camera_pictures_say_they_are_no_evidence(tmp_path, suffix):
    camrun._write(tmp_path / f"a{suffix}", np.full((8, 9, 3), 90.), camrun.NOTE)
    assert PF.read(tmp_path / f"a{suffix}")[0].shape == (8, 9, 4)
    assert suffix == ".bmp" or camrun.NOTE.encode() in (tmp_path / f"a{suffix}").read_bytes() or camrun.NOTE == Image.open(tmp_path / f"a{suffix}").text["Description"]


def test_every_redrawn_picture_says_so():
    """見やすい版・字の描き直し・見本で描いた絵は、絵のファイルの中に、描いた物だと書く"""
    from zrebytescale import retype, sample
    assert "読み取りには使わず" in camrun.REDRAWN and "描き直し" in camrun.BESIDE["clear"]
    assert "人が教えた字" in retype.NOTE and "見本で描いた" in sample.NOTE


def test_a_wrong_method_name_stops():
    from zrebytescale.draw.enlarge_set import picture
    from zrebytescale.stack import redraw
    with pytest.raises(ValueError):
        picture(np.zeros((8, 8, 4), np.uint8), 2, "drawm", "cel")
    with pytest.raises(ValueError):
        redraw(2, "spilt")
