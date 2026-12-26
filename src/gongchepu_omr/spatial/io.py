from pathlib import Path

import cv2
import numpy as np

from ..layout import scan

ROOT = Path(__file__).resolve().parent


def matrix(row):
    return np.fromstring(row["matrix"], sep=",", dtype="f").reshape(2, 3)


def cut(k, mat, left=-30, top=-16, w=156, h=464):
    m = mat.copy()
    m[:, 2] += m[:, :2] @ np.float32([left, top])
    return cv2.warpAffine(
        scan(k[0]), m, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=255
    )
