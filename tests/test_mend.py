"""Slivers after drawing again (drawing.mend_slivers): a streak of neither colour is painted over, an edge's
anti-aliasing and a sharp edge are kept, and what is left inside one colour is filled smoothly."""
import unittest

import numpy as np

from zrebytescale.draw.drawing import _off_mix, enlarge, mend_slivers


def two_colours(h=40, w=40):
    """Brown on the left, orange on the right, one half-mixed column between (an anti-aliased edge)."""
    a, b = np.array([90, 50, 20], np.float32), np.array([240, 130, 20], np.float32)
    out = np.zeros((h, w, 3), np.float32)
    out[:, :20] = a
    out[:, 21:] = b
    out[:, 20] = (a + b) / 2
    return out, a, b


class MendTest(unittest.TestCase):
    def test_a_mix_is_near_the_line_between_two_colours(self):
        pal = np.array([[0, 0, 0], [200, 100, 0]], np.float32)
        self.assertLess(_off_mix(np.array([[100, 50, 0]], np.float32), pal)[0], 1)
        self.assertGreater(_off_mix(np.array([[200, 200, 200]], np.float32), pal)[0], 100)

    def test_a_streak_of_neither_colour_is_painted_over(self):
        out, a, b = two_colours()
        ref = out.copy()
        out[10:13, 5:8] = (230, 225, 210)           # a pale fleck inside the brown
        ink = np.zeros(out.shape[:2], np.float32)
        inside = np.ones(out.shape[:2], bool)
        fixed, stats = mend_slivers(out, ref, ink, inside, 2.0)
        np.testing.assert_allclose(fixed[10:13, 5:8], np.broadcast_to(a, (3, 3, 3)), atol=1)
        self.assertEqual(stats["found"], 1)
        self.assertEqual(stats["mended"] + stats["filled"], 1)

    def test_an_edge_is_kept(self):
        out, a, b = two_colours()
        ref = out.copy()
        ref[:, 18:23] = (a + b) / 2                  # the smooth enlargement is soft at the edge
        ink = np.zeros(out.shape[:2], np.float32)
        inside = np.ones(out.shape[:2], bool)
        fixed, _ = mend_slivers(out, ref, ink, inside, 1.0)
        np.testing.assert_array_equal(fixed, out)

    def test_a_darker_line_is_not_touched_but_a_lighter_one_is(self):
        out, a, b = two_colours()
        ref = out.copy()
        ink = np.zeros(out.shape[:2], np.float32)
        out[5:30, 8] = (10, 5, 5)                    # a dark line, sharper than the smooth one: kept
        ink[5:30, 8] = 1
        out[30:33, 30:32] = (250, 245, 240)          # a pale run-in on the line beside the orange
        ink[30:33, 30:32] = 1
        inside = np.ones(out.shape[:2], bool)
        fixed, _ = mend_slivers(out, ref, ink, inside, 1.0)
        np.testing.assert_array_equal(fixed[5:30, 8], out[5:30, 8])
        self.assertLess(np.abs(fixed[30:33, 30:32] - b).max(), 2)

    def test_mend_false_draws_as_before(self):
        rng = np.random.default_rng(0)
        img = np.zeros((24, 24, 4), np.uint8)
        img[..., 3] = 255
        img[:, :12, :3] = (200, 120, 40)
        img[:, 12:, :3] = (40, 60, 160)
        img[11:13, :, :3] = 10
        a = enlarge(img, 2, mend=False)
        b = enlarge(img, 2, mend=False)
        np.testing.assert_array_equal(a.picture, b.picture)
        self.assertIsNone(a.mend)
        self.assertIsNotNone(enlarge(img, 2).mend)


if __name__ == "__main__":
    unittest.main()
