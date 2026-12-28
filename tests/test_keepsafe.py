"""渡された絵を上書きしない・古い絵を残さない・向きと明るさを読み違えない・メモリを使いすぎない"""
import json

import cv2
import numpy as np
import pytest
from PIL import Image

from zrebytescale import camrun, moonrun, skyfile
from zrebytescale.cli import main
from zrebytescale.draw import enlargefolder as E
from zrebytescale.draw import picfile as PF


def pic(seed=0, w=96, h=72):
    y, x = np.mgrid[:h, :w]
    a = np.float32(np.dstack([120 + 60 * np.sin((x + 3 * seed) / 9), 110 + 50 * np.cos(y / 7), 90 + .8 * x]))
    cv2.circle(a, (30 + seed, 36), 14, (30, 24, 40), 2, cv2.LINE_AA)
    return np.uint8(np.clip(a, 0, 255))


def put(path, a, **k):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(a).save(path, **k)
    return path


# ── 上書きしない ─────────────────────────────────
@pytest.mark.parametrize("command", ["crop", "folder"])
def test_the_clear_picture_is_never_written_over(tmp_path, command, capsys):
    src, clear = put(tmp_path / "元" / "a.png", cv2.GaussianBlur(pic(), (0, 0), 1.5)), put(tmp_path / "清書" / "a.png", pic())
    was = clear.read_bytes()
    to = ["-o", str(clear), "--box=10,10,40,40"] if command == "crop" else ["-o", str(clear.parent)]
    assert main([command, str(src), *to, "--from", str(clear)]) == 2
    assert clear.read_bytes() == was and "別の" in capsys.readouterr().out


def test_the_map_of_moon_does_not_cover_a_given_picture(tmp_path):
    """後から足す「合わない所」の絵も、はじめの検査に入れる"""
    room = tmp_path / "月"
    for i in range(8):
        put(room / f"月_{i}.png", pic(i))
    asked = put(room / "空_合わない所.png", pic(9))
    was = asked.read_bytes()
    with pytest.raises(moonrun.MoonError, match="別の名前"):
        moonrun.run([room], room / "空.png")
    assert asked.read_bytes() == was


def test_a_letter_mended_from_a_clear_picture_never_covers_it(tmp_path, capsys):
    src, clear = put(tmp_path / "a.png", pic()), put(tmp_path / "清書.png", pic())
    was = clear.read_bytes()
    assert main(["letter", str(src), "-o", str(clear), "--box=10,10,40,20", "--text=A", "--scale", "2", "--from", str(clear)]) == 2
    assert clear.read_bytes() == was and "別の名前" in capsys.readouterr().out


# ── 連番の途中を直した後に、古い絵を残さない ─────────────────
class Row:
    """番号の続く絵。place(絵の名前, 絵) で入れ、run() で、作り直した絵の名前を返す"""

    def __init__(s, at):
        s.src, s.out = at / "絵", at / "大"

    def place(s, n, a):
        put(s.src / f"c{n:03d}.png", a)

    def run(s, **how):
        got = E.run([s.src], s.out, say=lambda *_: None, method="auto", **how)
        assert not got["failed"]
        s.record = json.loads((s.out / E.RECORD).read_text(encoding="utf-8"))["pictures"]
        return [int(r["name"][1:4]) for r in got["rows"] if not r.get("kept")]


@pytest.fixture
def row(tmp_path, monkeypatch):
    monkeypatch.setattr(E, "AFTER", 3)                                   # 短い連番で試すため、先を見る長さも短くする
    r = Row(tmp_path)
    for n in range(12):
        r.place(n, pic(n % 6 if n < 8 else n) if n < 8 else 255 - pic(n))      # 8 から、別の場面。6・7 は、0・1 と同じ絵
    assert r.run() == list(range(12)) and r.run() == []
    assert {r.record[f"c{n:03d}.png"]["cut"] for n in range(8)} == {"c000.png"} and r.record["c011.png"]["cut"] == "c008.png"
    return r


def test_a_changed_frame_takes_the_frames_that_leaned_on_it_along(row):
    row.place(9, 255 - pic(20))
    assert row.run() == [8, 9, 10, 11]                                   # 前の場面は、そのまま
    assert row.run() == []
    row.place(5, pic(25))
    assert row.run() == [2, 3, 4, 5]                                     # 先を見ていた前の 3 コマと、そのコマ。6・7 は 0・1 の写し。次の場面は、そのまま
    assert row.run() == []


def test_two_scenes_that_become_one_are_made_again(row):
    for n in range(8, 12):
        row.place(n, pic(n))                                             # 後ろの場面が、前の場面の続きになる
    assert row.run() == [0, 1, 2, 3, 4, 5, 8, 9, 10, 11][3:] and row.record["c011.png"]["cut"] == "c000.png"
    row.place(8, 255 - pic(8))                                           # 1 コマだけが、別の場面になる
    assert row.run() == [3, 4, 5, 8, 9, 10, 11] and row.record["c011.png"]["cut"] == "c009.png"
    assert row.run() == []


def test_frames_put_in_or_taken_out_count_as_a_change(row):
    (row.src / "c009.png").unlink()
    assert row.run() == [8, 10, 11]
    row.place(12, 255 - pic(12))
    assert row.run() == [8, 10, 11, 12]
    assert row.run() == []


def test_a_copy_follows_the_frame_it_was_copied_from(row):
    row.place(2, pic(22))
    again = row.run()
    assert again[:6] == [0, 1, 2, 3, 4, 5]
    for a, b in ((0, 6), (1, 7)):
        assert (row.out / f"c{a:03d}.png").read_bytes() == (row.out / f"c{b:03d}.png").read_bytes()


def test_a_record_that_does_not_say_what_was_leaned_on_is_not_trusted(row):
    f = row.out / E.RECORD
    d = json.loads(f.read_text(encoding="utf-8"))
    for q in d["pictures"].values():
        q.pop("beside", None)
    f.write_text(json.dumps(d), encoding="utf-8")
    assert row.run()[:6] == [0, 1, 2, 3, 4, 5]


def test_frames_made_one_by_one_are_kept_too(tmp_path, monkeypatch):
    """連番としてまとめて直せなかった時の、1 枚ずつ作った絵"""
    from zrebytescale import film

    def fails(*a, **k):
        raise ValueError("直せない")
        yield
    r = Row(tmp_path)
    with monkeypatch.context() as m:
        m.setattr(film, "enlarge", fails)
        for n in range(3):
            r.place(n, pic(n))
        assert r.run() == [0, 1, 2] and r.run() == []
        r.place(3, pic(3))
        assert r.run() == [0, 1, 2, 3] and r.run() == []
        r.place(0, pic(10))
        assert r.run() == [0, 1]                                         # 前のコマが変わった物も
    (tmp_path / "絵" / "c001.png").unlink()
    assert 0 in r.run() and r.run() == []


# ── メモリと明るさ ─────────────────────────────
def test_pictures_are_not_all_held_at_once(tmp_path, monkeypatch):
    for i in range(12):
        put(tmp_path / f"a{i:02d}.png", pic(i))
    one = pic().nbytes
    monkeypatch.setattr(skyfile.room, "free", lambda: 12 * one)          # 空きメモリが、絵 12 枚分しか無い計算機
    get, many, _ = camrun._source([tmp_path])
    assert many == 12
    for i in range(12):
        assert np.array_equal(get(i), pic(i))
    held = [v for v in get.__closure__ if isinstance(v.cell_contents, dict) and any(isinstance(a, np.ndarray) for a in v.cell_contents.values())]
    assert sum(a.nbytes for v in held for a in v.cell_contents.values()) <= 4 * one
    assert sum(a.nbytes for a in skyfile._kept.values()) <= 4 * one
    del get, held
    import gc
    gc.collect()
    assert not skyfile._kept


def test_a_dark_first_frame_does_not_set_the_brightness(tmp_path):
    """16 ビットかどうかは、中身の明るさではなく、ファイルの数の形で決める"""
    dark, light = np.full((40, 40, 3), 200, np.uint16), np.full((40, 40, 3), 40000, np.uint16)
    for n, a in (("0.png", dark), ("1.png", light)):
        cv2.imencode(".png", a)[1].tofile(tmp_path / n)
    get = camrun._source([tmp_path])[0]
    assert get(0).max() == 1 and abs(int(get(1).max()) - 40000 / 257) < 1


# ── 横向きの印のある写真 ───────────────────────────
@pytest.mark.parametrize("name", ("a.jpg", "a.png", "a.webp", "a.tif"))
@pytest.mark.parametrize("way", (1, 3, 6, 8))
def test_the_size_told_is_the_size_read(tmp_path, name, way):
    e = Image.Exif()
    e[274] = way
    f = put(tmp_path / name, pic(), exif=e)
    assert PF.size(f) == PF.read(f)[0].shape[1::-1] == ((72, 96) if way > 4 else (96, 72))
