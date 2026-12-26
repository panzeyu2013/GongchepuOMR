import cv2
import numpy as np


def norm(g):
    z = np.clip((249 - g.astype("f")) / 203.0, 0, 1) ** 0.78
    return cv2.resize(z, (48, 244), interpolation=cv2.INTER_AREA)
