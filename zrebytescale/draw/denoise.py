# 元：長編制作デスク v2.14 anime/denoise.py（Apache-2.0、同じ作者）。要る所だけを写した。
"""Noise taken out of a generated clip where the picture is flat — compression blocks, grain, the speckle of
a fill — with lines, edges and details left exactly as they are.

Each frame is denoised with non-local means (OpenCV fastNlMeansDenoisingColored: a pixel is averaged with
pixels whose surroundings look alike, so a flat fill evens out without smearing into its neighbours), and
the result is used only where the frame is flat: the grey step per pixel (Sobel, lightly blurred) under
FLAT_LO takes the denoised pixel fully, over FLAT_HI keeps the original — a line or the edge of an eye is
never touched. Where the denoised pixel is more than MOST_DE from the original (something real, not noise)
the original stays too."""
from __future__ import annotations

import cv2
import numpy as np

from .palette import to_lab

STRENGTH = 4.0         # filter strength (NL-means h): 3 light … 8 strong
FLAT_LO = 5.0          # grey step per px under which a place is flat (denoised fully) ...
FLAT_HI = 14.0         # ... and over which it is a line, an edge or a detail (left as it is)
MOST_DE = 10.0         # a denoised pixel further than this from the original is not noise: kept original


def flat_mask(rgb: np.ndarray, lo: float = FLAT_LO, hi: float = FLAT_HI) -> np.ndarray:
    grey = cv2.cvtColor(np.ascontiguousarray(rgb[..., :3]), cv2.COLOR_RGB2GRAY).astype(np.float32)
    step = np.hypot(cv2.Sobel(grey, cv2.CV_32F, 1, 0), cv2.Sobel(grey, cv2.CV_32F, 0, 1)) / 4
    step = cv2.dilate(step, np.ones((3, 3), np.uint8))           # keep a pixel's margin around every edge
    return np.clip((hi - step) / (hi - lo), 0, 1)


def denoise_frame(frame: np.ndarray, strength: float = STRENGTH) -> tuple[np.ndarray, float]:
    """(frame, share of the picture changed)."""
    rgb = np.ascontiguousarray(frame[..., :3])
    clean = cv2.fastNlMeansDenoisingColored(rgb, None, strength, strength, 5, 15)
    wgt = flat_mask(rgb)
    d = np.linalg.norm(to_lab(clean) - to_lab(rgb), axis=2)
    wgt *= np.clip((MOST_DE * 1.5 - d) / (MOST_DE * 0.5), 0, 1)
    out = frame.copy()
    out[..., :3] = np.clip(rgb + wgt[..., None] * (clean.astype(np.float32) - rgb) + 0.5, 0, 255).astype(np.uint8)
    return out, float((wgt > 0.05).mean())
