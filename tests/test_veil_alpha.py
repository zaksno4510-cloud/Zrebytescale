"""拡大の外枠（drawing.outline_up、2026-12-20）：広く半透明な所は、その濃さのまま大きくする。縁は今までどおり、くっきり切る。"""
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from zrebytescale.draw import drawing as D  # noqa: E402
from zrebytescale.draw import layered as L  # noqa: E402


def picture(veil=None):
    """A solid round body (its edge one pixel soft) with a veil beside it: 24 px of one thinness."""
    a = np.zeros((80, 120), np.float32)
    cv2.circle(a, (35, 40), 24, 1.0, -1, cv2.LINE_AA)
    a = cv2.GaussianBlur(a, (0, 0), .5)
    if veil is not None:
        a[28:52, 75:99] = veil
    rgb = np.full((80, 120, 3), (190, 60, 50), np.float32)
    return np.dstack([rgb, a * 255]).round().astype(np.uint8)


class Veil(unittest.TestCase):
    def both(self, img, k=3):
        h, w = img.shape[:2]
        yield "layers", L.enlarge_layers(img, k).picture
        yield "drawn", D.enlarge(img, k).picture

    def test_a_thin_veil_keeps_its_thinness(self):
        for veil in (.3, .45, .6, .75):
            for way, big in self.both(picture(veil)):
                with self.subTest(way=way, veil=veil):
                    self.assertAlmostEqual(float(big[40 * 3 - 12:40 * 3 + 12, 87 * 3 - 12:87 * 3 + 12, 3].mean()) / 255, veil, delta=.03)

    def test_made_small_again_it_is_the_picture(self):
        rng = np.random.default_rng(3)
        patch = cv2.resize(rng.random((6, 6)).astype(np.float32), (24, 24), interpolation=cv2.INTER_NEAREST) * .7 + .15
        img = picture(patch)
        for way, big in self.both(img):
            small = cv2.resize(big[..., 3].astype(np.float32), (120, 80), interpolation=cv2.INTER_AREA)
            with self.subTest(way=way):
                self.assertLess(np.abs(small - img[..., 3])[30:50, 77:97].mean(), 14)

    def test_an_edge_is_cut_as_before(self):
        """No veil: not one pixel of the outline is other than the cut made."""
        for img in (picture(), self.strand()):
            alpha = img[..., 3].astype(np.float32) / 255
            self.assertFalse(D.veil_of(alpha).any())

    @staticmethod
    def strand():
        a = np.zeros((80, 120), np.uint8)
        for x in (20, 50, 80):
            cv2.line(a, (x, 5), (x + 20, 75), 150, 1, cv2.LINE_AA)
            cv2.line(a, (x + 10, 5), (x + 25, 75), 255, 2, cv2.LINE_AA)
        return np.dstack([np.full((80, 120, 3), 60, np.uint8), a])


if __name__ == "__main__":
    unittest.main()
