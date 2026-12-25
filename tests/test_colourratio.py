import unittest
from pathlib import Path

import cv2
import numpy as np

from zrebytescale.draw import colourratio as CR
from zrebytescale.draw import palette as PA

SKIN, WHITE, BLUE, RED, INK = (252, 218, 190), (244, 243, 246), (70, 92, 124), (200, 60, 60), (30, 28, 32)
SAMPLE = Path(__file__).resolve().parents[1] / "作画見本_ナツ" / "materials" / "characters" / "natsu"


def _pal():
    sw = [PA.Swatch(tuple(float(v) for v in PA.to_lab(np.uint8([[c]]))[0, 0]), c, 0.1) for c in (SKIN, WHITE, BLUE, RED, INK)]
    return PA.Palette(sw)


def _figure():
    """A figure on a clear picture: a white dress, skin above, blue legs, a red ribbon on its left side."""
    img = np.zeros((160, 120, 4), np.uint8)

    def box(x0, y0, x1, y1, c):
        img[y0:y1, x0:x1] = (*c, 255)
    box(40, 20, 80, 50, SKIN)
    box(30, 50, 90, 110, WHITE)
    box(45, 110, 58, 150, BLUE)
    box(62, 110, 75, 150, BLUE)
    box(34, 66, 48, 74, RED)
    cv2.rectangle(img, (30, 50), (89, 109), (*INK, 255), 1)
    return img


def _big(img, scale, how=cv2.INTER_NEAREST):
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=how)


def _natsu_part():
    from zrebytescale.draw.kit import load_character
    base = np.clip(np.asarray(load_character(SAMPLE).base), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(base[300:900, 330:700])


def _far(x, y, least=40):
    """The pixels visibly different: colour (weighted by cover) or cover itself more than 40 of 255 apart."""
    def pre(p):
        p = p.astype(np.float32)
        return np.dstack([p[..., :3] * p[..., 3:] / 255, p[..., 3]])
    return np.abs(pre(x) - pre(y)).max(2) > least


class Ratios(unittest.TestCase):
    def setUp(self):
        self.pal, self.img = _pal(), _figure()

    def kinds(self, report):
        return sorted({f["kind"] for f in report["findings"]})


    def test_a_good_enlargement_passes_sharp_or_smooth_and_a_white_dress_raises_nothing(self):
        for scale, how in ((2, cv2.INTER_NEAREST), (4, cv2.INTER_LANCZOS4), (2, cv2.INTER_CUBIC)):
            r = CR.compare(self.img, _big(self.img, scale, how), self.pal)
            self.assertEqual(r["verdict"], "pass", (scale, how, r["findings"], r["places"][:3]))
            self.assertGreater(r["left_out"]["色の境目の 1px"], 0)

    def test_the_same_amount_in_another_place_is_a_position_finding(self):
        moved = self.img.copy()
        moved[66:74, 34:48] = (*WHITE, 255)
        moved[66:74, 72:86] = (*RED, 255)                                     # the ribbon on the other side
        r = CR.compare(self.img, _big(moved, 2), self.pal)
        self.assertIn("position", self.kinds(r))
        self.assertNotIn("lost", self.kinds(r))
        self.assertNotIn("area", [f["kind"] for f in r["findings"] if f["colour"] == 3])
        self.assertTrue(any("c83c3c" in p["from"] or "c83c3c" in p["to"] for p in r["places"]))

    def test_an_area_broken_in_pieces_is_a_split(self):
        broken = self.img.copy()
        for y in (68, 82, 96):
            broken[y:y + 3, 30:90] = (*SKIN, 255)                             # the dress cut across
        r = CR.compare(self.img, broken, self.pal)
        self.assertIn("split", [f["kind"] for f in r["findings"] if f["colour"] == 1])

    def test_a_colour_that_vanished_is_lost(self):
        gone = self.img.copy()
        gone[66:74, 34:48] = (*WHITE, 255)
        r = CR.compare(self.img, gone, self.pal)
        self.assertIn("lost", [f["kind"] for f in r["findings"] if f["colour"] == 3])

    def test_clear_parts_are_left_out_with_their_area_and_other_shapes_are_refused(self):
        holed = self.img.copy()
        holed[20:50, 40:80] = 0
        r = CR.compare(self.img, holed, self.pal)
        self.assertGreater(r["left_out"]["透明（元の絵）"], 1000)
        self.assertTrue({"hole", "lost"} <= set(self.kinds(r)), r["findings"])
        filled = self.img.copy()
        filled[:18, :] = (*SKIN, 255)
        self.assertIn("spill", self.kinds(CR.compare(self.img, filled, self.pal)))
        with self.assertRaises(CR.RatioError):
            CR.compare(self.img, np.zeros((100, 100, 4), np.uint8), self.pal)


    def test_only_the_differing_places_are_put_back_and_the_rest_is_untouched(self):
        good = CR.plain_enlarged(self.img, (480, 640))
        bad = good.copy()
        bad[260:300, 150:230] = 0                                             # a hole in the dress
        bad[200:240, 400:440] = (*RED, 255)                                   # colour spilled outside the figure
        bad[350:356, 130:350] = (*SKIN, 255)                                  # a line cut across
        r = CR.repair(self.img, bad, self.pal, ("lanczos",))
        self.assertGreaterEqual(len([p for p in r["places"] if p["way"]]), 3, r["places"])
        self.assertLess(r["after"]["differing_share"], 0.1 * r["before"]["differing_share"] + 1e-9)
        self.assertEqual(r["after"]["verdict"], "pass", r["after"]["findings"])
        self.assertTrue(np.array_equal(r["picture"][~r["changed"]], bad[~r["changed"]]))     # the rest byte for byte
        self.assertEqual(int(r["picture"][220, 420, 3]), 0)                     # clear in the original: clear again
        self.assertEqual(int(r["picture"][280, 190, 3]), 255)                   # the hole is filled


    def test_a_good_enlargement_is_not_touched(self):
        good = CR.plain_enlarged(self.img, (480, 640))
        r = CR.repair(self.img, good, self.pal, ("lanczos",))
        self.assertEqual(r["places"], [])
        self.assertTrue(np.array_equal(r["picture"], good))

    def test_every_way_gives_the_asked_size_and_a_white_dress_stays_white(self):
        for name in CR.SOURCES:
            pic = CR._way(name, self.img, (240, 320))
            self.assertEqual(pic.shape, (320, 240, 4), name)
        self.assertEqual(tuple(int(v) for v in CR.plain_enlarged(self.img, (240, 320))[160, 120, :3]), WHITE)
        with self.assertRaises(CR.RatioError):
            CR._way("other", self.img, (240, 320))


if __name__ == "__main__":
    unittest.main()
