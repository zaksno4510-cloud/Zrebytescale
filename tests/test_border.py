"""Hard borders drawn again at their place when enlarging (border.py, 2026-12-08)."""
import unittest

import numpy as np
from PIL import Image


def frame(H=48):
    """A panel's frame (black, with its grey rim) along a dark picture on the left and a light one on the
    right: the layers read it as fill on the left and as line on the right."""
    w = 2 * H
    img = np.full((2 * H, w, 4), 255, np.uint8)
    img[:H, :w // 2, :3] = 20
    img[:H, w // 2:, :3] = (210, 160, 110)
    img[H, :, :3] = 5
    img[H + 1, :, :3] = 123
    return img


def lower_edge(big, x, start):
    """Where the frame's lower edge crosses the middle lightness in column x (px of the new size)."""
    L = big[:, x, :3].astype(np.float32).mean(1)
    for y in range(start, start + 10):
        if L[y] < 128 <= L[y + 1]:
            return y + (128 - L[y]) / (L[y + 1] - L[y])
    return None


class Read(unittest.TestCase):
    def test_a_fills_border_is_read_and_a_thin_line_on_white_is_not(self):
        from zrebytescale.draw import border as BD
        img = np.full((40, 60, 3), 240, np.uint8)
        img[:, :30] = 30                                              # a dark fill beside a light one
        cover = np.zeros((40, 60), np.float32)
        img[20, 40:58] = 0                                            # a thin line on the light fill (ink)
        cover[20, 40:58] = 1
        b = BD.read(img, cover)
        self.assertTrue(b["mask"][5:35, 29:31].all())
        self.assertFalse(b["mask"][17:24, 44:54].any())

    def test_see_through_edges_are_left(self):
        from zrebytescale.draw import border as BD
        img = np.full((40, 60, 3), 240, np.uint8)
        img[:, :30] = 30
        alpha = np.full((40, 60), 255, np.uint8)
        alpha[:, 28:] = 0
        self.assertFalse(BD.read(img, None, alpha)["mask"][:, 26:32].any())


class Draw(unittest.TestCase):
    def test_the_border_is_drawn_at_its_place(self):
        from zrebytescale.draw import border as BD
        img = np.full((20, 40, 3), 250, np.uint8)
        img[:, :10] = 10
        img[:, 10] = 70                                               # a quarter light: dark covers 3/4 of px 10
        big = np.asarray(Image.fromarray(img).resize((160, 80), Image.BILINEAR))   # a soft enlargement
        out, rep = BD.redraw(big, img)
        L = out[40, :, :3].astype(np.float32).mean(1)
        x = next(i for i in range(150) if L[i] < 130 <= L[i + 1])
        x += (130 - L[x]) / (L[x + 1] - L[x])
        self.assertAlmostEqual(x + 0.5, 10.75 * 4, delta=0.75)      # at the place, not on the old px grid
        self.assertLessEqual(int(((L > 40) & (L < 220)).sum()), 3)  # about one px wide
        self.assertGreater(rep["kept"], 0)

    def test_not_enlarged_is_left_as_it_is(self):
        from zrebytescale.draw import border as BD
        img = np.full((20, 40, 3), 250, np.uint8)
        img[:, :10] = 10
        out, rep = BD.redraw(img, img)
        self.assertTrue((out == img).all())
        self.assertEqual(rep["kept"], 0.0)


def soft_step(wide=False):
    """A soft change between two colours (lightness 100 → 120): over two px (the original's size made it
    soft) or, wide, over twelve (drawn soft)."""
    img = np.full((24, 48, 3), 120, np.uint8)
    img[:, :20] = 100
    if wide:
        img[:, 14:26] = np.linspace(100, 120, 12).astype(np.uint8)[None, :, None]
    else:
        img[:, 20] = 110
    return img


class Soft(unittest.TestCase):
    def middle_px(self, row):
        return int(((row > 103) & (row < 117)).sum())

    def test_a_soft_border_made_soft_by_the_size_is_drawn_crisp(self):
        from zrebytescale.draw import border as BD
        img = soft_step()
        big = np.asarray(Image.fromarray(img).resize((192, 96), Image.BILINEAR))
        b = BD.read(img)
        self.assertTrue(b["soft"][4:20, 19:22].any())
        out, rep = BD.redraw(big, img)
        self.assertGreater(rep["soft"], 0)
        row = out[48, :, :3].astype(np.float32).mean(1)
        self.assertLess(self.middle_px(row), self.middle_px(big[48, :, :3].astype(np.float32).mean(1)))
        self.assertLessEqual(self.middle_px(row), 3)
        same, rep = BD.redraw(big, img, soft=False)                  # asked not to
        self.assertEqual(rep["soft"], 0.0)
        self.assertTrue((same == big).all())

    def test_a_wide_soft_change_and_the_kept_out_are_left(self):
        from zrebytescale.draw import border as BD
        self.assertFalse(BD.read(soft_step(wide=True))["soft"].any())
        img = soft_step()
        out = np.ones(img.shape[:2], bool)
        self.assertFalse(BD.read(img, keep_out=out)["soft"].any())


class SplitUp(unittest.TestCase):
    def test_a_frame_along_a_dark_area_does_not_break_where_it_hands_over(self):
        from zrebytescale.draw import border as BD
        from zrebytescale.draw.splitup import split_enlarge
        img = frame()
        size = (img.shape[1] * 2, img.shape[0] * 2)
        old, rep_old = split_enlarge(img, size, border=False, repair=False)
        new, rep = split_enlarge(img, size, repair=False)
        self.assertGreaterEqual(BD.breaks(old, img[..., :3])["count"], 1)   # the break this is for
        self.assertEqual(rep["border"]["after"]["count"], 0)
        self.assertGreater(rep["close_db"], rep_old["close_db"])
        ys = [lower_edge(new, x, 96) for x in range(4, size[0], 8)]
        self.assertTrue(all(y is not None for y in ys))
        self.assertLess(max(ys) - min(ys), 0.05)                     # one straight frame, no step



if __name__ == "__main__":
    unittest.main()
