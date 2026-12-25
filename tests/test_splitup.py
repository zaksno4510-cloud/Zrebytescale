"""Enlarging with the lines and the fills apart (splitup.py, 2026-12-07)."""
import unittest

import cv2
import numpy as np


def drawing():
    """A cel picture: a skin disc with a dark outline and a blue shirt with a shadow, on white."""
    p = np.full((96, 96, 4), 255, np.uint8)
    cv2.rectangle(p, (16, 52), (80, 92), (60, 90, 200, 255), -1)
    cv2.rectangle(p, (16, 74), (80, 92), (40, 60, 150, 255), -1)
    cv2.rectangle(p, (16, 52), (80, 92), (20, 15, 15, 255), 2)
    cv2.circle(p, (48, 32), 20, (240, 210, 190, 255), -1)
    cv2.circle(p, (48, 32), 20, (20, 15, 15, 255), 2)
    return p


class SplitUp(unittest.TestCase):





    def test_the_fills_are_our_own_by_default_and_gradations_kept(self):
        from zrebytescale.draw.splitup import split_enlarge
        pic = np.full((96, 128, 4), 255, np.uint8)
        ramp = np.linspace(90, 200, 128, dtype=np.float32)          # a slow gradation: 8-bit steps when enlarged
        pic[..., 0] = ramp.astype(np.uint8)[None, :]
        pic[..., 1] = (ramp * 0.8).astype(np.uint8)[None, :]
        pic[..., 2] = 120
        cv2.circle(pic, (64, 48), 20, (20, 15, 15, 255), 2)
        big, rep = split_enlarge(pic, (512, 384), repair=False)
        self.assertIn("自作", rep["fills"])
        gr = rep["gradation"]
        self.assertGreater(gr["count"], 0)
        self.assertGreater(gr["smoothed"], 0)
        _, off = split_enlarge(pic, (512, 384), repair=False, gradation=False)
        self.assertNotIn("gradation", off)



if __name__ == "__main__":
    unittest.main()
