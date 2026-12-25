"""Enlarging as two layers (layered.enlarge_layers): the colour enlarged smoothly, hard colour borders and
lines drawn sharp afterwards, wide dark areas kept as colour, and no colour that is in neither neighbour."""
import unittest

import cv2
import numpy as np

from zrebytescale.draw.drawing import DrawingError, _off_mix
from zrebytescale.draw.layered import enlarge_layers, sharpen_borders, thin_only


def flat(h=48, w=48, colour=(230, 200, 170)):
    img = np.zeros((h, w, 4), np.uint8)
    img[..., :3] = colour
    img[..., 3] = 255
    return img


def width_of(row: np.ndarray, dark: float) -> int:
    return int((row.max(axis=-1) < dark).sum())


class LayeredTest(unittest.TestCase):
    def test_a_hard_border_is_sharp_and_stays_where_it_was(self):
        img = flat()
        img[:, 24:, :3] = (150, 90, 80)                 # a cel shadow, no line
        r = enlarge_layers(img, 3)
        row = r.picture[72, :, 0].astype(np.float32)
        soft = cv2.resize(img, (144, 144), interpolation=cv2.INTER_LANCZOS4)[72, :, 0].astype(np.float32)
        between = lambda v: int(((v > 160) & (v < 220)).sum())
        self.assertLessEqual(between(row), 2)           # one or two pixels between the colours
        self.assertLess(between(row), between(soft))
        mid = int(np.argmax(row < 190))
        self.assertLessEqual(abs(mid - 72), 1)           # the border is at 24 × 3

    def test_a_soft_change_stays_soft(self):
        img = flat()
        ramp = np.linspace(230, 120, 48).astype(np.uint8)
        img[..., 0] = ramp[None, :]
        r = enlarge_layers(img, 3)
        soft = np.clip(cv2.resize(img, (144, 144), interpolation=cv2.INTER_LANCZOS4), 0, 255)
        self.assertLess(np.abs(r.picture[..., :3].astype(int) - soft[..., :3]).max(), 4)

    def test_a_thin_line_keeps_its_width_and_does_not_darken_the_fill(self):
        img = flat()
        img[:, 23:25, :3] = 20                         # a 2 px ink line
        r = enlarge_layers(img, 3)
        row = r.picture[72, :, :3]
        self.assertTrue(4 <= width_of(row, 110) <= 8)    # about 2 × 3
        self.assertLess(np.abs(row[:60].astype(int) - (230, 200, 170)).max(), 6)
        self.assertLess(np.abs(row[84:].astype(int) - (230, 200, 170)).max(), 6)

    def test_a_wide_dark_area_keeps_its_colour_and_its_outline(self):
        img = flat()
        img[14:34, 14:34, :3] = (110, 0, 0)            # a dark red cloth
        img[13, 13:35, :3] = img[34, 13:35, :3] = 10    # with a black line round it
        img[13:35, 13, :3] = img[13:35, 34, :3] = 10
        line = np.zeros((48, 48), np.float32)
        line[13:35, 13:35] = 1
        self.assertEqual(thin_only(line, rgb=img[..., :3].astype(np.float32))[24, 24], 0)
        r = enlarge_layers(img, 3)
        self.assertLess(np.abs(r.picture[72, 72, :3].astype(int) - (110, 0, 0)).max(), 8)
        self.assertLess(int(r.picture[72, 37:44, :3].max(axis=-1).min()), 40)   # the outline (13 × 3) is dark

    def test_no_colour_of_neither_neighbour(self):
        img = flat(colour=(240, 130, 20))
        img[:, :20, :3] = (90, 50, 20)
        img[30:, 20:, :3] = (250, 240, 230)
        img[:, 32:34, :3] = 15
        r = enlarge_layers(img, 3)
        pal = np.array([(240, 130, 20), (90, 50, 20), (250, 240, 230), (15, 15, 15)], np.float32)
        off = _off_mix(r.picture[..., :3].reshape(-1, 3).astype(np.float32), pal)
        self.assertLess(float(np.percentile(off, 99.9)), 30)

    def test_layers_are_kept_and_inputs_checked(self):
        img = flat()[..., :3]
        img[:, 20:22] = 20
        keep = {}
        r = enlarge_layers(img, 2, keep=keep)
        self.assertEqual(r.picture.shape, (96, 96, 4))
        self.assertEqual(keep["colour"].shape, (96, 96, 3))
        self.assertEqual(keep["lines"].shape, (96, 96, 4))
        self.assertGreater(int(keep["lines"][..., 3].max()), 200)
        with self.assertRaises(DrawingError):
            enlarge_layers(img, 2, style="watercolour")
        with self.assertRaises(DrawingError):
            enlarge_layers(img, 9)

    def test_borders_off_leaves_the_smooth_colour(self):
        hi = np.zeros((30, 30, 3), np.float32)
        hi[:, 15:] = 200
        hi = cv2.GaussianBlur(hi, (0, 0), 2)
        out, wgt = sharpen_borders(hi, 3, diff=500)
        np.testing.assert_allclose(out, hi, atol=1e-3)
        self.assertEqual(float(wgt.max()), 0.0)


if __name__ == "__main__":
    unittest.main()
