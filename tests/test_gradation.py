"""Gradations kept as gradations when enlarging (gradation.py, 2026-12-07)."""
import unittest

import cv2
import numpy as np


def ramp(h=80, w=120, lo=60.0, hi=200.0):
    """A slow left-to-right gradation (in 8-bit steps) beside a flat area and a hard edge."""
    col = np.zeros((h, w, 3), np.float32)
    r = np.round(np.linspace(lo, hi, w, dtype=np.float32))
    col[...] = r[None, :, None]
    col[:, :, 2] = 100
    return col


class Read(unittest.TestCase):
    def test_a_gradation_is_told_by_its_direction_rate_and_ends(self):
        from zrebytescale.draw import gradation as GR
        g = GR.read(ramp())
        self.assertGreater(g["mask"].mean(), 0.5)
        reg = max(g["regions"], key=lambda r: r["px"])
        self.assertTrue(reg["angle"] < 10 or reg["angle"] > 350, reg["angle"])     # lighter to the right
        self.assertAlmostEqual(reg["rate"], 140 / 119 * 0.886, delta=0.25)        # lightness per px
        self.assertLess(reg["start"][0], reg["end"][0])

    def test_flat_edges_ink_and_texture_are_not_gradations(self):
        from zrebytescale.draw import gradation as GR
        col = np.full((80, 120, 3), 150, np.float32)
        col[:, 60:] = 60                                              # a hard edge, flat on both sides
        self.assertFalse(GR.read(col)["mask"].any())
        noisy = ramp() + np.random.default_rng(1).normal(0, 12, (80, 120, 1)).astype(np.float32)
        self.assertLess(GR.read(noisy)["mask"].mean(), 0.1)          # texture
        cover = np.zeros((80, 120), np.float32)
        cover[:, 50:70] = 1                                           # ink across it
        self.assertFalse(GR.read(ramp(), cover)["mask"][:, 50:70].any())


class Keep(unittest.TestCase):
    def test_steps_are_drawn_again_by_the_rate(self):
        from zrebytescale.draw import gradation as GR
        col = ramp(lo=100, hi=130)                                    # 30 levels over 120 px: wide steps
        big = cv2.resize(col, (480, 320), interpolation=cv2.INTER_NEAREST)   # the steps 4× as wide
        out, g = GR.protect(big, col)
        self.assertGreater(g["smoothed"], 0.5)
        before = GR.check(big, col, g)["steps"]
        after = GR.check(out, col, g)["steps"]
        self.assertLess(after, before * 0.6)

    def test_invented_strokes_are_brought_back_and_the_rest_left(self):
        from zrebytescale.draw import gradation as GR
        col = ramp()
        col[30:34, 20:24] += 15                                       # the original's own soft fleck
        big = cv2.resize(col, (240, 160), interpolation=cv2.INTER_CUBIC)
        made = big.copy()
        cv2.line(made, (150, 20), (200, 140), (30, 30, 30), 2)          # a stroke the original has not
        out, g = GR.protect(made, col)
        self.assertGreater(g["drawn_back"], 0)
        self.assertLess(np.abs(out[60:100, 160:190] - big[60:100, 160:190]).max(), 12)
        self.assertGreater(float(GR.check(made, col, g)["invented"]), float(GR.check(out, col, g)["invented"]))
        fleck = big[60:68, 40:48]                                     # the original's fleck stays
        self.assertLess(np.abs(out[60:68, 40:48] - fleck).max(), 4)

    def test_nothing_to_keep_leaves_the_fills_as_they_are(self):
        from zrebytescale.draw import gradation as GR
        col = np.full((60, 60, 3), 128, np.float32)
        big = cv2.resize(col, (120, 120))
        out, g = GR.protect(big, col)
        np.testing.assert_array_equal(out, big)
        self.assertEqual(g["regions"], [])


if __name__ == "__main__":
    unittest.main()
