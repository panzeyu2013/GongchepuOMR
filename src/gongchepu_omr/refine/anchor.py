import numpy as np

from ..wide.net import decode, normalize, probabilities
from .common import high


def anchors(net, strips, enhanced=False):
    transform = high if enhanced else normalize
    out = []
    for p, m in probabilities(net, [transform(im) for im in strips]):
        out.append(
            [(4 * t * 392 / (244 if enhanced else 196), p[t], z) for _, _, t, _, z in decode(p, m)]
        )
    return out


def focus(strip, rows, j):
    # Anchor is from the old recognizer, never a labelled centre.
    y = round(rows[j][0])
    gap1 = y - int(rows[j - 1][0]) if j else 110
    gap2 = int(rows[j + 1][0]) - y if j + 1 < len(rows) else 110
    start = y - 40
    raw = np.full((128, 96), 255, np.uint8)
    raw[max(0, -start) : min(128, 392 - start)] = strip[max(0, start) : start + 128]
    return raw, gap1, gap2
