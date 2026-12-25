import unittest

import cv2
import numpy as np

from zrebytescale.draw.drawing import DrawingError, _fill_in, enlarge


def disc_picture(size=96, fill=(230, 120, 40)):
    """A filled disc with a dark anti-aliased outline on a transparent sheet, and a small white dot inside
    it ringed in dark (an eyelet)."""
    big = 8
    canvas = np.zeros((size * big, size * big, 4), np.uint8)
    c = size * big // 2
    cv2.circle(canvas, (c, c), int(size * big * 0.38), (30, 30, 40, 255), -1)
    cv2.circle(canvas, (c, c), int(size * big * 0.38) - 2 * big, (*fill, 255), -1)
    e = (c + 14 * big, c - 10 * big)
    cv2.circle(canvas, e, 4 * big, (30, 30, 40, 255), -1)
    cv2.circle(canvas, e, 3 * big, (250, 250, 250, 255), -1)
    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)


class DrawingTest(unittest.TestCase):
    def test_size_colours_and_outline(self):
        img = disc_picture()
        r = enlarge(img, 4)
        self.assertEqual(r.picture.shape, (384, 384, 4))
        p = r.picture.astype(int)
        # inside keeps its own colour, the corner stays empty, the outline stays dark
        self.assertLess(np.abs(p[192 + 60, 192, :3] - (230, 120, 40)).max(), 6)
        self.assertEqual(p[5, 5, 3], 0)
        ring = p[192, 192 - int(384 * 0.38) + 4]
        self.assertLess(ring[:3].max(), 90)
        self.assertGreater(r.psnr, 30)

    def test_small_part_kept(self):
        img = disc_picture()
        r = enlarge(img, 4)
        ex, ey = (48 + 14) * 4, (48 - 10) * 4
        self.assertGreater(r.picture[ey, ex, :3].min(), 200)      # the white eyelet is still white

    def test_edges_are_sharp(self):
        # two flat colours meeting on an anti-aliased slant, no line
        big = np.zeros((64 * 8, 64 * 8, 4), np.uint8)
        big[...] = (40, 60, 200, 255)
        pts = np.array([[0, 0], [64 * 8, 0], [64 * 8, 20 * 8], [0, 44 * 8]], np.int32)
        cv2.fillPoly(big, [pts], (240, 220, 80, 255))
        img = cv2.resize(big, (64, 64), interpolation=cv2.INTER_AREA)
        r = enlarge(img, 4, lines=False)
        row = r.picture[128, :, 2].astype(float)                   # blue goes 80 → 200 across the edge
        between = np.sum((row > 95) & (row < 185))
        self.assertLessEqual(between, 5)       # a hard edge (about 3 px along a row across this slant), not a blur
        lz = cv2.resize(img, (256, 256), interpolation=cv2.INTER_LANCZOS4)[128, :, 2].astype(float)
        self.assertGreater(np.sum((lz > 95) & (lz < 185)), between)

    def test_fill_in_keeps_known(self):
        v = np.random.RandomState(0).rand(40, 50, 3).astype(np.float32) * 255
        src = np.zeros((40, 50), bool)
        src[5:15, 5:15] = True
        out = _fill_in(v, src)
        self.assertTrue(np.isfinite(out).all())
        np.testing.assert_allclose(out[src], v[src], atol=1e-3)

    def test_scale_and_style_checked(self):
        with self.assertRaises(DrawingError):
            enlarge(disc_picture(), 1.0)
        with self.assertRaises(DrawingError):
            enlarge(disc_picture(), 2.0, style="oil")

    def test_paint_keeps_soft_changes(self):
        # a soft painted gradient stays a gradient in "paint" (no hard step is made in it)
        x = np.linspace(0, 1, 64, dtype=np.float32)
        img = np.zeros((64, 64, 4), np.uint8)
        img[..., 0] = (60 + 180 * x)[None, :]
        img[..., 1] = 120
        img[..., 2] = (220 - 160 * x)[None, :]
        img[..., 3] = 255
        r = enlarge(img, 2, style="paint")
        row = r.picture[64, :, 0].astype(float)
        self.assertLess(np.abs(np.diff(row)).max(), 12)


if __name__ == "__main__":
    unittest.main()
