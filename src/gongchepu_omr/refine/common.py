from pathlib import Path

import cv2
import numpy as np

from ..layout import page

BASE = Path(__file__).resolve().parent


def idx(k):
    _p, c, i = k
    return 18 * (c - 1) + i - 1


def get(k, mode="strips"):
    return page(k[0])[mode][idx(k)]


def high(s):
    # Keep the full strip including long runs. Contrast stretch faded board marks.
    ink = np.clip((249 - s.astype("f")) / 207, 0, 1)
    ink = ink**0.76
    return cv2.resize(ink[:, 5:91], (48, 244), interpolation=cv2.INTER_AREA)
