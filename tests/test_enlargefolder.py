"""現場の連番フォルダを渡して、同じ名前・同じ種類で返る (独立 1, 2026-12-20)."""
import argparse
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from zrebytescale.draw import enlargefolder as EF
from zrebytescale.draw import hardup as HU
from zrebytescale.draw import picfile as PF


def cel(x=0, soft=False):
    a = np.full((90, 120, 4), 255, np.uint8)
    line = cv2.LINE_AA if soft else cv2.LINE_8
    cv2.circle(a, (50 + x, 45), 26, (230, 120, 90, 255), -1, line)
    cv2.circle(a, (50 + x, 45), 26, (20, 20, 30, 255), 1, line)
    cv2.line(a, (10, 80), (110, 66), (20, 20, 30, 255), 1, line)
    return a


class EnlargeFolderTest(unittest.TestCase):
    def setUp(self):
        self.t = tempfile.TemporaryDirectory()
        self.d = Path(self.t.name)
        self.src, self.out = self.d / "A", self.d / "大"
        self.src.mkdir()

    def tearDown(self):
        self.t.cleanup()

    def go(self, *more, **k):
        return EF.run([self.src], self.out, say=lambda *_: None, **k)

    def test_the_same_folder_comes_back_larger(self):
        """TGA, TIFF, PNG with their dpi, in a folder in a folder: the same names, kinds, dpi; the originals untouched."""
        (self.src / "B").mkdir()
        Image.fromarray(cel()).save(self.src / "A0001.tga", compression="tga_rle")
        Image.fromarray(cel(4)[..., :3]).save(self.src / "A0002.png", dpi=(144, 144))
        Image.fromarray(cel(8)).save(self.src / "B" / "B0001.tif", dpi=(300, 300))
        (self.src / "timesheet.xdts").write_text("x", encoding="utf-8")
        was = {f: f.read_bytes() for f in self.src.rglob("*") if f.is_file()}
        got = self.go(method="layers")
        self.assertEqual((3, []), (len(got["rows"]), got["failed"]))
        self.assertEqual({"A0001.tga", "A0002.png", "B/B0001.tif", EF.RECORD}, {f.relative_to(self.out).as_posix() for f in self.out.rglob("*") if f.is_file()})
        with Image.open(self.out / "A0002.png") as im:
            self.assertEqual(((240, 180), "RGB", 144), (im.size, im.mode, round(im.info["dpi"][0])))
        with Image.open(self.out / "B/B0001.tif") as im:
            self.assertEqual(((240, 180), 300), (im.size, round(float(im.info["dpi"][0]))))
        with Image.open(self.out / "A0001.tga") as im:
            self.assertEqual(((240, 180), "TGA"), (im.size, im.format))
        self.assertEqual(was, {f: f.read_bytes() for f in was})

    def test_a_flat_cel_stays_in_its_own_colours_and_its_lines_whole(self):
        line = np.where(cel()[..., 0] < 60, 0, 255).astype(np.uint8)
        Image.fromarray(line > 0).save(self.src / "line.png")
        Image.fromarray(cel()).save(self.src / "cel.png")
        Image.fromarray(cel(soft=True)).save(self.src / "soft.png")
        rows = {r["name"]: r for r in self.go(method="layers", scale=3.0)["rows"]}
        self.assertEqual(["色数のまま", "色数のまま", "layers"], [rows[n]["way"] for n in ("line.png", "cel.png", "soft.png")])
        with Image.open(self.out / "line.png") as im:
            self.assertEqual("1", im.mode)
            big = np.asarray(im)
        self.assertEqual(cv2.connectedComponents((line == 0).astype(np.uint8))[0], cv2.connectedComponents((~big).astype(np.uint8))[0], "a line broke")
        self.assertAlmostEqual((line == 0).mean(), (~big).mean(), delta=.25 * (line == 0).mean())
        colours = lambda a: {tuple(c) for c in np.unique(np.asarray(a).reshape(-1, 4), axis=0).tolist()}      # noqa: E731
        self.assertEqual(colours(cel()), colours(Image.open(self.out / "cel.png").convert("RGBA")))

    def test_stopped_it_goes_on_and_a_held_frame_is_the_same_picture(self):
        for i, x in enumerate((0, 0, 5), 1):
            Image.fromarray(cel(x, soft=True)).save(self.src / f"A{i:04d}.png")
        first = self.go(method="layers")
        self.assertEqual("A0001.png", first["rows"][1]["same_as"])
        self.assertEqual((self.out / "A0001.png").read_bytes(), (self.out / "A0002.png").read_bytes())
        (self.out / "A0003.png").write_bytes(b"half")
        Image.fromarray(cel(9, soft=True)).save(self.src / "A0002.png")
        again = {r["name"]: bool(r.get("kept")) for r in self.go(method="layers")["rows"]}
        self.assertEqual({"A0001.png": False, "A0002.png": False, "A0003.png": False}, again, "the frame before looked at the one that changed")
        self.assertFalse(any(r.get("kept") for r in self.go(method="layers", scale=1.5)["rows"]), "other settings are another picture")

    def test_several_at_once_are_the_same_pictures(self):
        for i in range(3):
            Image.fromarray(cel(3 * i, soft=True)).save(self.src / f"A{i:04d}.png")
        self.go(method="layers")
        got = EF.run([self.src], self.d / "並", method="layers", jobs=3, say=lambda *_: None)
        self.assertEqual((["A0000.png", "A0001.png", "A0002.png"], []), ([r["name"] for r in got["rows"]], got["failed"]))
        for i in range(3):
            self.assertEqual((self.out / f"A{i:04d}.png").read_bytes(), (self.d / "並" / f"A{i:04d}.png").read_bytes())

    def test_no_more_at_once_than_the_memory_holds(self):
        from unittest import mock
        Image.fromarray(np.zeros((2000, 2000, 3), np.uint8)).save(self.src / "a.png")
        files = [self.src / "a.png"] * 20
        with mock.patch.object(EF.os, "cpu_count", return_value=16):
            for free, n in ((4e9, 1), (40e9, 2), (4e12, 8)):
                with mock.patch.object(EF, "_free", return_value=free):
                    self.assertEqual(n, EF.at_once(None, files), free)
        self.assertGreater(EF._free(), 1e8)
        self.assertEqual(3, EF.at_once(3, files))

    def test_a_broken_cel_is_named_and_the_rest_is_made(self):
        Image.fromarray(cel()).save(self.src / "A0001.png")
        (self.src / "A0002.png").write_bytes((self.src / "A0001.png").read_bytes()[:200])
        Image.fromarray(cel(3)).save(self.src / "A0003.png")
        from zrebytescale.cli import main
        with contextlib.redirect_stdout(io.StringIO()) as said:
            self.assertEqual(1, main(["folder", str(self.src), "-o", str(self.out)]))
        self.assertIn("できた絵 2 / 3 枚", said.getvalue())
        self.assertIn("できなかった絵：A0002.png", said.getvalue())
        self.assertFalse((self.out / "A0002.png").exists())
        self.assertEqual(["A0002.png"], [f["name"] for f in json.loads((self.out / EF.RECORD).read_text(encoding="utf-8"))["failed"]])

    def test_thin_hard_lines_are_not_sent_to_a_person_but_a_lost_line_is(self):
        a = np.full((200, 160, 4), 255, np.uint8)
        for k in range(9):
            cv2.ellipse(a, (80, 100), (12 + 7 * k, 20 + 8 * k), 20 * k, 0, 300, (0, 0, 0, 255), 1, cv2.LINE_8)
        Image.fromarray(a[..., 0] > 0).save(self.src / "L0001.png")
        got = self.go()
        self.assertEqual(([], "色数のまま"), (got["look"], got["rows"][0]["way"]))
        big = np.asarray(Image.open(self.out / "L0001.png").convert("RGBA")).copy()
        big[:, :160] = 255                                  # 半分の線が消えた
        self.assertLess(EF.closeness(a, big, True), EF.LOOK)

    def test_another_program_reads_how_far_it_is(self):
        Image.fromarray(cel()).save(self.src / "A0001.png")
        (self.src / "A0002.png").write_bytes((self.src / "A0001.png").read_bytes()[:200])
        Image.fromarray(cel()).save(self.src / "A0003.png")
        p = argparse.ArgumentParser()
        EF.arguments(p)

        def ask(*more):
            with contextlib.redirect_stdout(io.StringIO()) as said:
                code = EF.run_cli(p.parse_args([str(self.src), "-o", str(self.out), "--json", "--jobs", "1", *more]))
            return code, [json.loads(line) for line in said.getvalue().splitlines()]

        code, lines = ask()
        self.assertEqual((1, 4), (code, len(lines)))
        self.assertEqual([1, 2, 3], [e["done"] for e in lines[:3]])
        self.assertEqual({"A0001.png": True, "A0002.png": False, "A0003.png": True}, {e["name"]: e["ok"] for e in lines[:3]})
        self.assertEqual("A0001.png", next(e for e in lines if e.get("name") == "A0003.png")["same_as"])
        self.assertEqual(("end", 1, 2, 3, ["A0002.png"]), (*(lines[3][k] for k in ("event", "code", "made", "asked")), [f["name"] for f in lines[3]["failed"]]))
        (self.src / "A0002.png").unlink()
        code, lines = ask()
        self.assertEqual((0, [True, True]), (code, [e["kept"] for e in lines[:2]]))
        self.out = self.src / "中"
        code, lines = ask()
        self.assertEqual((2, "end", 2), (code, lines[0]["event"], lines[0]["code"]))


    def test_a_dotted_slope_one_pixel_wide_is_not_lost(self):
        a = np.full((60, 60, 4), 255, np.uint8)
        for i in range(5, 55):
            a[i, i] = (0, 0, 0, 255)
        big = HU.enlarge(a, (120, 120), PF.hard(a))
        black = (big[..., 0] == 0).astype(np.uint8)
        self.assertEqual(2, cv2.connectedComponents(black)[0], "one line, in one piece")
        self.assertAlmostEqual(1, black.sum() / 200, delta=.35)

    def test_never_over_the_originals(self):
        Image.fromarray(cel()).save(self.src / "A0001.png")
        for out in (self.src, self.src / "大", self.d):
            with self.assertRaises(EF.FolderError):
                EF.run([self.src], out, say=lambda *_: None)
        with self.assertRaises(EF.FolderError):
            EF.run([self.src / "A0001.png"], self.src, say=lambda *_: None)

    def test_a_soft_drawing_comes_back_sharp_at_its_own_size(self):
        """The line comes back dark and as thin as it was; a clean drawing is left alone."""
        clean = cel(soft=True)
        Image.fromarray(clean).save(self.src / "clean.png")
        soft = cv2.GaussianBlur(clean, (0, 0), 1.2)
        Image.fromarray(soft).save(self.src / "soft.png")
        rows = {r["name"]: r for r in self.go(scale=1.0, unblur=True)["rows"]}
        read = lambda n: np.asarray(Image.open(self.out / n).convert("RGBA")).astype(int)      # noqa: E731
        self.assertEqual(0, rows["clean.png"]["unblur"])
        self.assertTrue((read("clean.png") == clean).all())
        self.assertAlmostEqual(1.2, rows["soft.png"]["unblur"], delta=.3)
        got, was = read("soft.png"), clean.astype(int)
        far = lambda a: float(np.abs(a[..., :3] - was[..., :3]).mean())                        # noqa: E731
        self.assertLess(far(got), far(soft.astype(int)) * .6)
        ink = lambda a: float((255 - a[58:80, 88:106, :3]).sum())                              # noqa: E731
        self.assertAlmostEqual(1, ink(got) / ink(was), delta=.12)
        self.assertLess(got[58:80, 88:106].min(), soft[58:80, 88:106].min() - 40, "dark again")
        self.assertLessEqual(int(got[..., :3].max()), 255)
        self.assertEqual(2, len(EF.run([self.src], self.d / "直す", scale=1.0, repair="しない", say=lambda *_: None)["failed"]), "nothing to mend was said")

    def test_files_that_cannot_say_what_they_hold(self):
        clear = cel()
        clear[:20, :20, 3] = 0
        with self.assertRaises(PF.PicFileError):
            PF.write(self.d / "a.jpg", clear)
        Image.fromarray((np.arange(100 * 100).reshape(100, 100) * 6).astype(np.uint16)).save(self.d / "deep.png")
        pic, info = PF.read(self.d / "deep.png")
        self.assertTrue(info.deep)
        self.assertGreater(len(np.unique(pic[..., 0])), 200)

    def test_a_dark_deep_picture_stays_dark(self):
        """16 ビットの暗い絵：絵の中のいちばん明るい所でなく、ファイルの深さから明るさを決める"""
        dark = np.tile(np.linspace(0, 200, 64), (48, 1))
        for name, a, top in (("a.png", dark.astype(np.uint16), 1), ("a.tif", dark.astype(np.uint16), 1), ("b.tif", (dark * 300).astype(np.uint16), 233),
                             ("c.tif", (dark / 400).astype(np.float32), 128), ("d.tif", dark.astype(np.float32), 200)):
            Image.fromarray(a).save(self.src / name)
            pic, info = PF.read(self.src / name)
            self.assertAlmostEqual(top, int(pic[..., 0].max()), delta=1, msg=name)
            self.assertTrue(info.deep)
        self.assertEqual([], self.go(method="layers")["failed"])
        with Image.open(self.out / "b.tif") as im:
            self.assertEqual("L", im.mode)                         # 白黒の絵は、白黒のまま

    def test_a_photo_marked_sideways_stands_up(self):
        a, tag = np.zeros((40, 60, 3), np.uint8), Image.Exif()
        a[:, :20], tag[0x0112] = 255, 6                            # 右へ 90 度回して見せる印
        Image.fromarray(a).save(self.src / "a.jpg", exif=tag)
        pic = PF.read(self.src / "a.jpg")[0]
        self.assertEqual((60, 40), pic.shape[:2])
        self.assertTrue(pic[5, 20, 0] > 200 and pic[50, 20, 0] < 50)

    def test_a_picture_with_nothing_to_mend_is_the_same_file(self):
        """JPEG は、書き直すたびに傷む：直す所の無い絵は、ファイルのまま写す"""
        a = cv2.GaussianBlur(cel()[..., :3], (0, 0), .4)
        for i in range(2):
            Image.fromarray(np.roll(a, i * 7, 1)).save(self.src / f"{'ab'[i]}.jpg", quality=92, subsampling=0)
        (self.src / "c.jpg").write_bytes((self.src / "a.jpg").read_bytes())
        Image.fromarray(cv2.GaussianBlur(a, (0, 0), 1.6)).save(self.src / "z.jpg", quality=95)
        got = self.go(scale=1.0)
        self.assertEqual([], got["failed"])
        for n in "abc":
            self.assertEqual((self.src / f"{n}.jpg").read_bytes(), (self.out / f"{n}.jpg").read_bytes(), n)
        self.assertNotEqual((self.src / "z.jpg").read_bytes(), (self.out / "z.jpg").read_bytes())
        self.assertEqual([], [f.name for f in self.out.iterdir() if ".part" in f.name])

    def test_the_colours_of_a_jpeg_are_written_whole(self):
        """色を 2×2 画素ずつまとめて書くと、細い色の線がにじむ"""
        a = np.full((64, 64, 3), 255, np.uint8)
        a[:, 20::12] = (230, 20, 30)
        PF.write(self.d / "a.jpg", a)
        self.assertLess(np.abs(PF.read(self.d / "a.jpg")[0][..., :3].astype(int) - a).max(), 40)


if __name__ == "__main__":
    unittest.main()
