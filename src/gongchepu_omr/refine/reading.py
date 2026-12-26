from collections import Counter

import cv2
import numpy as np

from ..layout import scan
from ..wide.detect import features
from ..wide.net import Joint
from ..wide.pages import BASE as WIDE
from ..wide.pages import rectify
from ..wide.prior import Prior
from ..wide.symbols import BITS
from .anchor import anchors
from .common import BASE
from .local import Local, patch


def pool(seqs):
    # Vote on note count. Average at emission peaks, independently of the model stride.
    n = Counter(len(s) for s in seqs).most_common(1)[0][0]
    chosen = [s for s in seqs if len(s) == n]
    return [
        (
            np.mean([s[j][0] for s in chosen]),
            np.mean([s[j][1] for s in chosen], 0),
            np.mean([s[j][2] for s in chosen], 0),
        )
        for j in range(n)
    ]


def transform(x, dx, dy, scale):
    return cv2.warpAffine(x, np.float32([[1, 0, dx], [0, scale, dy]]), (96, 392), borderValue=255)


def native_inputs(p, data):
    info = data["info"]
    offsets = (-22, 22)
    im = scan(p)
    result = []
    for dy in offsets:
        z = [rectify(im, x, y + dy) for _, _, _, x, y in info]
        result.append(
            {
                "strips": np.stack([s for s, mat in z]),
                "transforms": np.stack([mat for s, mat in z]),
                "lyrics": data["lyrics"],
            }
        )
    return result


def reframe(p, data, gate):
    # With faint or displaced beginnings, search both adjacent offsets. Never use a known lyric.
    g = gate.probabilities(features(data))
    s = data["strips"].copy()
    t = data["transforms"].copy()
    best = g.copy()
    alternatives = native_inputs(p, data)
    for alt in alternatives:
        q = gate.probabilities(features(alt))
        take = (g < 0.65) & (q > best) & (q > 0.70)
        best[take] = q[take]
        s[take] = alt["strips"][take]
        t[take] = alt["transforms"][take]
    return s, t, g, best


class Stack:
    def __init__(self):
        self.old = Joint.load(WIDE / "joint.npz")
        self.mix = Joint.load(WIDE / "mixed.npz")
        self.high = Joint.load(BASE / "tuned.npz")
        self.local = Local.load()
        self.prior = Prior()

    def signals(self, strips):
        a = anchors(self.old, strips)
        b = anchors(self.mix, strips)
        c = anchors(self.high, strips, True)
        d = anchors(self.high, [transform(x, -2, 2.5, 0.96) for x in strips], True)
        e = anchors(self.old, [transform(x, 2, -2, 1.04) for x in strips])
        result = []
        patches = []
        for strip, rows in zip(strips, zip(a, c, b, d, e)):
            # Map the two scaled views into raw strip coordinates for local patches.
            left, hi, mix, z1, z2 = rows
            views = [
                left,
                hi,
                mix,
                [((y - 2.5) / 0.96, p, m) for y, p, m in z1],
                [((y + 2) / 1.04, p, m) for y, p, m in z2],
            ]
            seq = pool(views)
            for j in range(len(seq)):
                patches.append(patch(strip, seq, j))
            result.append([seq, views, []])
        if patches:
            x, prev_gap, next_gap = zip(*patches)
            mm, pp, _ = self.local.prob(np.stack(x), np.column_stack([prev_gap, next_gap]))
            k = 0
            for seq, _, tgt in result:
                for _ in seq:
                    tgt.append((np.r_[0.0, pp[k]], mm[k]))
                    k += 1
        return result

    def read(self, signal, local=0.48, threshold=0.43, prior=0.15, dot=0.6):
        seq, _views, patches = signal
        rows = []
        for (_y, p, m), (p2, m2) in zip(seq, patches):
            factor = np.array([dot if c in "cd" else local for c, j in BITS], dtype="f")
            predm = (1 - factor) * m + factor * m2
            predp = p.copy()
            predp[1:] = p[1:] / (1 - p[0] + 1e-6) * 0.85 + 0.15 * p2[1:]
            rows.append((predp, predm))
        return self.prior.read(rows, prior, threshold), rows
