import cv2
import numpy as np

from .io import cut


def lane(k, mat):
    return cut(k, mat, -16, -12, 128, 432)


def norm(img, a=0, dx=0, dy=0):
    if a or dx or dy:
        img = cv2.warpAffine(
            img, np.float32([[1, a, dx - a * 64], [0, 1, dy]]), (128, 432), borderValue=255
        )
    return cv2.resize(
        np.clip((249 - img.astype("f")) / 203, 0, 1) ** 0.76,
        (48, 244),
        interpolation=cv2.INTER_AREA,
    )
