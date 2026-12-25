"""Fills: holes and spills along lines, painting a closed area, smoothing hard steps."""
import unittest

import cv2
import numpy as np

from zrebytescale.draw.fill import fix
from zrebytescale.draw.palette import to_lab

RED, BLUE, INK = (200, 40, 40), (50, 80, 200), (25, 20, 20)


def two_fields(alpha=True):
    """Red left, blue right, a dark line between them and round the outside; RGBA on transparent."""
    img = np.zeros((160, 200, 4), np.uint8)
    img[20:140, 20:100, :3] = RED
    img[20:140, 100:180, :3] = BLUE
    img[20:140, 20:180, 3] = 255
    cv2.rectangle(img, (20, 20), (179, 139), INK + (255,), 3)
    cv2.line(img, (100, 20), (100, 139), INK + (255,), 3)
    return img if alpha else np.ascontiguousarray(img[..., :3])


def de(a, b):
    return float(np.linalg.norm(to_lab(np.uint8([[a]]))[0, 0] - to_lab(np.uint8([[b]]))[0, 0]))


class FillTest(unittest.TestCase):
    def test_spill_and_hole_put_right(self):
        img = two_fields()
        img[50:70, 102:104, :3] = RED                      # red pushed over the line onto the blue side
        img[90:110, 102:104, 3] = 0                        # paint missing against the line (see-through)
        img[118:128, 102:112, :3] = (230, 210, 40)         # a thick yellow patch against the line: drawn, not a slip
        fixed, rep = fix(img)
        self.assertEqual((rep.spills, rep.holes), (1, 1))
        self.assertLess(de(fixed[60, 102, :3], BLUE), 5)
        self.assertLess(de(fixed[100, 102, :3], BLUE), 5)
        self.assertEqual(int(fixed[100, 102, 3]), 255)
        self.assertEqual(tuple(fixed[123, 107, :3]), (230, 210, 40))   # thick: left
        rest = ~rep.changed
        self.assertTrue((fixed[rest] == img[rest]).all())

    def test_round_highlight_against_line_is_left(self):
        img = two_fields()
        cv2.circle(img, (108, 80), 5, (250, 250, 250, 255), -1)   # a white dot touching the line
        fixed, rep = fix(img)
        self.assertEqual(rep.pixels, 0)
        self.assertTrue((fixed == img).all())

    def test_clean_picture_untouched(self):
        img = two_fields(alpha=False)
        fixed, rep = fix(img)
        self.assertEqual(rep.pixels, 0)




if __name__ == "__main__":
    unittest.main()
