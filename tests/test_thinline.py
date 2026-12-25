"""Thin lines kept as lines when enlarging (thinline.py, 2026-12-07)."""
import unittest

import cv2
import numpy as np


def sheet(h=80, w=120):
    return np.full((h, w, 4), 255, np.uint8)


def ink_of(cover):
    return np.zeros(cover.shape + (3,), np.float32)


class Read(unittest.TestCase):
    def test_a_thin_line_is_thin_and_a_thick_one_is_not(self):
        from zrebytescale.draw import thinline as TL
        cover = np.zeros((80, 120), np.float32)
        cv2.line(cover, (10, 20), (110, 26), 1.0, 1, cv2.LINE_AA)        # 1 px, spread by anti-aliasing
        cv2.line(cover, (10, 55), (110, 55), 1.0, 6)                       # 6 px
        tl = TL.read(cover, ink_of(cover))
        y = tl["px"][:, 1]
        thin_line, thick_line = (y >= 15) & (y <= 31), (y >= 50) & (y <= 60)
        self.assertGreater(tl["thin"][thin_line].mean(), 0.8)
        self.assertFalse(tl["thin"][thick_line].any())
        w = tl["width"][thin_line & tl["thin"]]
        self.assertTrue(0.6 < float(np.median(w)) < 1.6, np.median(w))

    def test_the_centre_is_found_between_pixels(self):
        from zrebytescale.draw import thinline as TL
        cover = np.zeros((40, 80), np.float32)
        cover[19, 5:75] = 0.5                       # a 1 px line half on row 19, half on row 20: centre 19.5
        cover[20, 5:75] = 0.5
        tl = TL.read(cover, ink_of(cover))
        mid = tl["thin"] & (tl["px"][:, 0] > 15) & (tl["px"][:, 0] < 65)
        self.assertAlmostEqual(float(np.median(tl["y"][mid])), 19.5, delta=0.15)
        self.assertAlmostEqual(float(np.median(tl["width"][mid])), 1.0, delta=0.2)

    def test_two_lines_side_by_side_are_not_one(self):
        from zrebytescale.draw import thinline as TL
        cover = np.zeros((40, 80), np.float32)
        cover[17, 5:75] = 1.0
        cover[18, 5:75] = 0.3                       # the dip between them
        cover[19, 5:75] = 1.0
        tl = TL.read(cover, ink_of(cover))
        mid = (tl["px"][:, 0] > 15) & (tl["px"][:, 0] < 65)
        drawn_as_one = tl["thin"][mid] & (np.abs(tl["y"][mid] - 18) < 0.4)
        self.assertLess(drawn_as_one.mean(), 0.2)

    def test_a_dark_areas_edge_is_a_border_not_a_line(self):
        from zrebytescale.draw import thinline as TL
        cover = np.zeros((40, 80), np.float32)
        cover[20, 5:75] = 1.0
        fill = np.full((40, 80, 3), 240, np.float32)
        fill[21:, :] = 30                           # dark below: the 'line' is that area's edge
        ink = np.full((40, 80, 3), 30, np.float32)
        self.assertFalse(TL.read(cover, ink, fill=fill)["thin"].any())
        fill[21:, :] = 240                          # light on both sides: a line
        self.assertTrue(TL.read(cover, ink, fill=fill)["thin"].any())

    def test_a_small_circle_keeps_its_size(self):
        from zrebytescale.draw import thinline as TL
        cover = np.zeros((60, 60), np.float32)
        cv2.circle(cover, (30, 30), 7, 1.0, 1, cv2.LINE_AA)
        yy, xx = np.mgrid[0:60, 0:60]
        drawn = float((np.hypot(xx - 30, yy - 30) * cover).sum() / cover.sum())   # cv2's ring lies at 6.45
        tl = TL.read(cover, ink_of(cover))
        r = np.hypot(tl["x"][tl["thin"]] - 30, tl["y"][tl["thin"]] - 30)
        self.assertAlmostEqual(float(np.median(r)), drawn, delta=0.2)

    def test_a_break_is_joined_and_flecks_and_edges_are_left(self):
        from zrebytescale.draw import thinline as TL
        cover = np.zeros((40, 100), np.float32)
        cover[20, 5:48] = 1.0
        cover[20, 50:95] = 1.0                      # a 2 px break
        cover[30, 60:62] = 1.0                      # a fleck
        cover[1, 10:90] = 1.0                       # along the sheet's edge
        tl = TL.read(cover, ink_of(cover))
        self.assertGreaterEqual(tl["joined"], 1)
        y = tl["px"][:, 1]
        self.assertFalse(tl["thin"][y == 30].any())
        self.assertFalse(tl["thin"][y <= 2].any())


class Draw(unittest.TestCase):
    def test_a_line_is_drawn_with_its_width_times_the_enlargement(self):
        from zrebytescale.draw import thinline as TL
        cover = np.zeros((40, 80), np.float32)
        cover[19:21, 5:75] = 0.5                    # 1 px wide, centre 19.5
        tl = TL.read(cover, ink_of(cover))
        a, _ = TL.draw(tl, (160, 80))
        across = a[:, 80]                           # the middle column
        self.assertAlmostEqual(float(across.sum()), 2.0, delta=0.4)
        self.assertAlmostEqual(float((across * np.arange(80)).sum() / across.sum()), 39.5, delta=0.5)
        self.assertGreater(float(a[:, 30:130].max(0).min()), 0.9)   # unbroken along it

    def test_a_line_thinner_than_a_pixel_is_drawn_lighter(self):
        from zrebytescale.draw import thinline as TL
        cover = np.zeros((40, 80), np.float32)
        cover[20, 5:75] = 0.3                       # 0.3 px of ink
        tl = TL.read(cover, ink_of(cover))
        a, _ = TL.draw(tl, (120, 60))               # ×1.5: 0.45 px, drawn 1 px wide at 0.45
        col = a[:, 60]
        self.assertAlmostEqual(float(col.sum()), 0.45, delta=0.15)
        self.assertLess(float(col.max()), 0.6)


class Protect(unittest.TestCase):
    def setUp(self):
        from zrebytescale.draw import thinline as TL
        self.TL = TL
        self.cover = np.zeros((40, 80), np.float32)
        self.cover[19:21, 5:75] = 0.5
        self.ink = np.full((40, 80, 3), 20, np.float32)
        self.tl = TL.read(self.cover, self.ink)
        a, _ = TL.draw(self.tl, (160, 80))
        self.good = np.dstack([np.full((80, 160, 3), 20, np.float32), a * 255])

    def test_a_line_that_came_out_well_is_left_as_it_is(self):
        out, tl = self.TL.protect(self.good.copy(), self.cover, self.ink)
        self.assertFalse(tl["weak"].any())
        np.testing.assert_array_equal(out, self.good)

    def test_a_broken_line_is_filled_and_nothing_is_taken_away(self):
        broken = self.good.copy()
        broken[:, 60:76, 3] = 0                     # a break
        broken[:, 100:110, 3] *= 0.3                # a faded stretch
        out, tl = self.TL.protect(broken, self.cover, self.ink)
        self.assertTrue(tl["weak"].any())
        self.assertGreater(float(out[:, 60:76, 3].max(0).min()), 0.9 * 255)
        self.assertGreater(float(out[:, 100:110, 3].max(0).min()), 0.9 * 255)
        self.assertTrue((out[..., 3] >= broken[..., 3] - 1e-3).all())


if __name__ == "__main__":
    unittest.main()
