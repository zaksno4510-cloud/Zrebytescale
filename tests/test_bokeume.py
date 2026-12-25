"""ぼけ埋め・直しながら拡大 (12-13): a blurred picture drawn again with clean lines and its areas filled one colour,
two colours with a sharp border (cel) or a smooth gradation, so it comes out sharp (a little different from the
original, and the change is measured)."""
import unittest

import cv2
import numpy as np

from zrebytescale.draw import bokeume as B


def _rgba(rgb):
    return np.dstack([rgb, np.full(rgb.shape[:2], 255, np.uint8)])


def _soft(img, s):
    return cv2.GaussianBlur(img, (0, 0), s)


def _ring():
    """A dark ring on a pale fill, blurred."""
    img = np.full((64, 64, 3), (225, 225, 230), np.uint8)
    cv2.circle(img, (32, 32), 20, (30, 30, 40), 2, cv2.LINE_AA)
    return _rgba(_soft(img, 1.4))


def _grey_share(rgb):
    """How much of the picture is half-way between ink and fill (a soft edge)."""
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(float)
    return float(((g > 70) & (g < 190)).mean())


def _box(inside):
    """A square outlined in ink; inside(x, y) gives the fill's colour."""
    img = np.full((72, 72, 3), (240, 240, 240), np.uint8)
    for y in range(12, 60):
        for x in range(12, 60):
            img[y, x] = inside(x, y)
    cv2.rectangle(img, (11, 11), (60, 60), (25, 25, 30), 2)
    return img


class BokeUmeTest(unittest.TestCase):
    def test_a_blurred_line_comes_out_sharp(self):
        src = _ring()
        out, rep = B.mend(src, 3.0)
        self.assertEqual(out.shape[:2], (192, 192))
        plain = cv2.resize(src, (192, 192), interpolation=cv2.INTER_LANCZOS4)
        self.assertLess(_grey_share(out[..., :3]), 0.5 * _grey_share(plain[..., :3]))
        g = cv2.cvtColor(out[..., :3], cv2.COLOR_RGB2GRAY)
        self.assertLess(int(g[96, 96 + 60]), 110)                    # the ring is still there, on its place
        self.assertGreater(rep["lines"], 0)

    def test_a_gradation_stays_a_smooth_gradation(self):
        img = _box(lambda x, y: (200 - 2 * (x - 12), 120, 100 + 2 * (x - 12)))
        rng = np.random.default_rng(3)
        noisy = np.clip(img.astype(int) + rng.integers(-14, 15, img.shape), 0, 255).astype(np.uint8)
        noisy = _soft(noisy, 1.2)
        out, rep = B.mend(_rgba(noisy), 2.0)
        row = out[72, 40:100, :3].astype(float)                       # across the inside, at twice the size
        self.assertGreater(row[0, 0] - row[-1, 0], 45)               # red falls, blue rises: still a gradation
        self.assertGreater(row[-1, 2] - row[0, 2], 45)
        self.assertLess(np.abs(np.diff(row, axis=0)).max(), 6)       # and smooth: the noise is gone
        self.assertGreaterEqual(rep["areas"]["グラデーション"], 1)

    def test_a_soft_shadow_border_is_cut_sharp(self):
        # the shadow airbrushed soft (3 px) inside a line that is blurred less (1.2 px), as an enlarged cel shows
        two = np.zeros((72, 72, 3), np.uint8)
        two[:, :36], two[:, 36:] = (235, 200, 180), (180, 130, 120)
        two = _soft(two, 3.0)
        img = _box(lambda x, y: tuple(int(v) for v in two[y, x]))
        out, rep = B.mend(_rgba(_soft(img, 1.2)), 2.0)
        row = out[72, 40:100, :3].astype(float)
        light, dark = np.array([235, 200, 180]), np.array([180, 130, 120])
        between = [p for p in row if np.linalg.norm(p - light) > 15 and np.linalg.norm(p - dark) > 15]
        self.assertLessEqual(len(between), 3)                         # the shadow's edge is one sharp border
        self.assertGreaterEqual(rep["areas"]["二色"], 1)

    def test_one_colour_area_is_filled_one_colour(self):
        img = _box(lambda x, y: (90, 160, 210))
        rng = np.random.default_rng(5)
        noisy = np.clip(img.astype(int) + rng.integers(-10, 11, img.shape), 0, 255).astype(np.uint8)
        out, rep = B.mend(_rgba(noisy), 1.0)
        inside = out[20:52, 20:52, :3].reshape(-1, 3).astype(float)
        self.assertLess(inside.std(0).max(), 1.5)
        self.assertGreaterEqual(rep["areas"]["一色"], 1)

    def test_the_change_from_the_original_is_measured_and_small(self):
        out, rep = B.mend(_ring(), 2.0)
        self.assertIn("changed", rep)
        self.assertLess(rep["changed"], 14.0)

    def test_outside_the_lasso_nothing_changes(self):
        src = _ring()
        mask = np.zeros(src.shape[:2], bool)
        mask[:, :32] = True
        out, _ = B.mend(src, 1.0, mask=mask)
        self.assertTrue(np.array_equal(out[:, 40:], src[:, 40:]))
        self.assertFalse(np.array_equal(out[:, :24], src[:, :24]))

    def test_the_clear_outside_stays_clear(self):
        src = _ring()
        alpha = np.zeros(src.shape[:2], np.uint8)
        cv2.circle(alpha, (32, 32), 26, 255, -1)
        src[..., 3] = alpha
        out, _ = B.mend(src, 2.0)
        self.assertEqual(int(out[2, 2, 3]), 0)
        self.assertEqual(int(out[64, 64, 3]), 255)


class AnOpaqueFrameTest(unittest.TestCase):
    """12-13: a whole frame (opaque, its lines blurred so nothing is closed) read as one area must not be painted
    two flat colours: an area whose paint does not match the original is left as it is."""

    def test_a_frame_with_open_lines_keeps_its_colours(self):
        img = np.full((120, 160, 4), 255, np.uint8)
        img[..., :3] = (248, 246, 247)                       # the paper, most of the frame
        img[20:100, 30:70, :3] = (40, 70, 100)               # dark trousers
        img[20:60, 70:110, :3] = (230, 190, 160)             # skin
        img[60:100, 70:110, :3] = (30, 140, 140)             # jacket
        img[..., :3] = cv2.GaussianBlur(img[..., :3], (0, 0), 2.0)   # soft: no line closes anything
        out, rep = B.mend(img, 2.0)
        skin = out[60:100, 160:200, :3].astype(float).mean((0, 1))
        jacket = out[140:180, 160:200, :3].astype(float).mean((0, 1))
        self.assertLess(np.abs(skin - (230, 190, 160)).max(), 25, skin)
        self.assertLess(np.abs(jacket - (30, 140, 140)).max(), 25, jacket)


class TwoColoursMustHoldTheMiddleTooTest(unittest.TestCase):
    """12-13: the middle of a two-colour area is only the soft edge between the two: a colour off the line between
    them (skin, a jacket, in a frame read as one area) is not an edge, so the area is not two colours."""

    def test_colours_off_the_line_between_the_two_are_not_two_colours(self):
        rng = np.random.default_rng(0)
        paper = np.tile([248.0, 246.0, 247.0], (8800, 1))   # the paper is most of it: it must not hide the rest
        trousers = np.tile([52.0, 76.0, 103.0], (600, 1))
        skin = np.tile([200.0, 150.0, 120.0], (300, 1))
        jacket = np.tile([30.0, 120.0, 120.0], (300, 1))
        cols = np.concatenate([paper, trousers, skin, jacket]) + rng.normal(0, 1.5, (10000, 3))
        xy = rng.uniform(0, 100, (10000, 2))
        self.assertNotEqual(B._kind(cols.astype(np.float32), xy.astype(np.float32))[0], "二色")

    def test_a_soft_edge_between_two_colours_still_is(self):
        rng = np.random.default_rng(1)
        a, b = np.array([52.0, 76.0, 103.0]), np.array([248.0, 246.0, 247.0])
        s = np.concatenate([np.zeros(4000), np.ones(5000), rng.uniform(0, 1, 1000)])[:, None]
        cols = a * (1 - s) + b * s + rng.normal(0, 1.5, (10000, 3))
        xy = rng.uniform(0, 100, (10000, 2))
        self.assertEqual(B._kind(cols.astype(np.float32), xy.astype(np.float32))[0], "二色")


class WiredTest(unittest.TestCase):
    def test_the_enlarger_has_mend_as_a_way(self):
        from zrebytescale.draw.enlarge_set import picture
        out = picture(_ring(), 2.0, "mend", "cel")
        self.assertEqual(out.shape[:2], (128, 128))




class DrawBiggerThenShrinkTest(unittest.TestCase):
    """12-13 ユーザー「倍率の2倍くらいにして縮小するようになれば綺麗になる？」: drawn at twice the size and made small (the
    trial: rine's face at 12x made 6x had smoother strands and eyes than drawn at 6x)."""

    def test_twice_the_size_unless_too_many_pixels(self):
        from zrebytescale.draw import enlarge_set as E
        self.assertEqual(E.over((800, 600)), 2.0)
        big = E.over((6000, 6000))
        self.assertGreaterEqual(big, 1.0)
        self.assertLessEqual(6000 * 6000 * big * big, E.OVER_MOST_PX * 1.01)

    def test_shrinking_keeps_clear_edges_free_of_a_dark_rim(self):
        from zrebytescale.draw import enlarge_set as E
        a = np.zeros((40, 40, 4), np.uint8)
        a[10:30, 10:30] = (250, 250, 250, 255)            # a white square; the clear outside is black, alpha 0
        small = E.shrink(a, (20, 20))
        edge = small[4:16, 5]                              # the square's left edge, half covered
        self.assertTrue(all(int(p[0]) > 200 for p in edge if p[3] > 20))

    def test_the_enlarger_draws_bigger_and_shrinks(self):
        from zrebytescale.draw import enlarge_set as E
        seen = []
        real = E.split_picture
        try:
            E.split_picture = lambda arr, size, *a, **k: (seen.append(size), np.zeros((size[1], size[0], 4), np.uint8))[1]
            out = E.picture(_ring(), 3.0, "split", "cel")
        finally:
            E.split_picture = real
        self.assertEqual(seen, [(384, 384)])
        self.assertEqual(out.shape[:2], (192, 192))


if __name__ == "__main__":
    unittest.main()
