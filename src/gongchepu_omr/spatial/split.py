import cv2

from ..wide.symbols import unpack
from .io import cut


def find(k, mat, ys, code):
    notes = unpack(code)
    if not any("5" in m for _, m in notes[:-1]):
        return
    g = cut(k, mat, 0, 0, 96, 460)
    stats = cv2.connectedComponentsWithStats((g < 140).astype("uint8"), 8)[2][1:]
    for j, (_, m) in enumerate(notes[:-1]):
        if "5" not in m or j >= len(ys) - 1:
            continue
        t = ys[j + 1]
        for x, y, w, h, a in stats:
            if not (
                5 < x <= 51
                and abs(y + h // 2 - t) < 17
                and 8 <= w <= 18
                and 7 <= h <= 17
                and a >= 43
            ):
                continue
            for u, v, ww, hh, z in stats:
                if not (
                    10 <= u - x <= 22
                    and -5 <= v - y <= 6
                    and 17 <= ww <= 30
                    and 11 <= hh <= 23
                    and 87 < z < 209
                ):
                    continue
                if abs(v + hh / 2 - t) > 16 or abs(x + w - u) > 7:
                    continue
                yield j + 1, int(x), int(y), int(u + ww), int(v + hh)
