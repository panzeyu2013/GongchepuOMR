import cv2
import numpy as np

from ..refine.common import get
from ..refine.inserts import expanded
from .verifier import crop, structure


def lateral(g):
    stats = cv2.connectedComponentsWithStats((g < 132).astype("uint8"), 8)[2][1:].tolist()
    for x, y, w, h, a in stats:
        if not (
            100 <= x
            and x + w < 190
            and 19 <= w <= 43
            and 26 <= h <= 48
            and 200 < a < 675
            and 60 < y < 320
        ):
            continue
        # Detached compact left radical, with a short corner still farther left.
        for u, v, d, b, area in stats:
            if not (
                8 <= d <= 19
                and 8 <= b <= 19
                and 58 <= area <= 190
                and 2 <= x - u <= 20
                and -4 <= v - y <= h / 2
            ):
                continue
            if not any(
                6 <= j <= 20
                and 5 <= height <= 18
                and 40 <= s <= 190
                and 0 <= u - i - j <= 12
                and 0 <= t - v <= 23
                for i, t, j, height, s in stats
            ):
                continue
            cx, cy = (u + x + w) // 2, y + h // 2
            yield cx, cy, crop(g, cx, cy)


def find(k, model):
    img = expanded(k)
    for x, y, patch in lateral(img):
        q = float(model.score([patch])[0])
        if structure(patch, q)[0]:
            a, b = get(k, "transforms") @ np.array([x - 32, y, 1])
            yield [*k, round(a), round(b), round(q, 5), "侧小眼在末音与小字之间，归属待核"]
