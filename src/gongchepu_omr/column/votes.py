import json
from collections import Counter

import cv2
import numpy as np

from ..refine.common import BASE as REFINED
from ..refine.local import patch
from ..refine.reading import Stack, pool
from ..study.detail import Detail, extract
from ..wide.net import Joint, decode, probabilities
from ..wide.symbols import BITS
from .io import ROOT
from .local import Local, band, patches
from .preprocess import norm


def extra_views(model, strips):
    images = []
    for offset in (0, -0.065, 0.065):
        for g in strips:
            mat = np.float32([[1, offset, -offset * 45], [0, 1, 0]])
            images.append(
                norm(cv2.warpAffine(g, mat, (96, 392), borderValue=255)) if offset else norm(g)
            )
    preds = []
    for p, m in probabilities(model, images):
        preds.append([(4 * t * 392 / 244, p[t], mm) for _, _, t, _, mm in decode(p, m)])
    n = len(strips)
    return list(zip(preds[:n], preds[n : 2 * n], preds[2 * n :]))


class Model:
    def __init__(self):
        self.stack = Stack()
        self.detail = Detail.load()
        self.base = json.loads((REFINED / "config.json").read_text(encoding="utf-8"))
        self.local = Local.load()
        self.extra = Joint.load(ROOT / "ctc.npz")

    def observe(self, im, strips, trans, update=True):
        raw = self.stack.signals(strips)
        alt = extra_views(self.extra, strips)
        news = []
        local = []
        detail = []
        for i, (s, entry, other, mat) in enumerate(zip(strips, raw, alt, trans)):
            seq, views, _prior = entry
            # Change note count only with corroboration across resolutions.
            n, count = Counter(map(len, other)).most_common(1)[0]
            if (
                update
                and n != len(seq)
                and n > 0
                and count == 3
                and (not seq or sum(len(v) == n for v in views) >= 2)
            ):
                seq = pool([v for v in (*views, *other) if len(v) == n])
                entry[0] = seq
                entry[2] = []
                news.extend((i, patch(s, seq, j)) for j in range(len(seq)))
            if seq:
                detail.extend(extract(s, seq, j) for j in range(len(seq)))
                local.extend(patches(band(im, mat), seq))
        if news:
            x, prev_gap, next_gap = zip(*(v for i, v in news))
            mm, pp, _ = self.stack.local.prob(np.stack(x), np.column_stack([prev_gap, next_gap]))
            for (i, _), p, m in zip(news, pp, mm):
                raw[i][2].append((np.r_[0.0, p], m))
        if detail:
            x, prev_gap, next_gap = zip(*detail)
            fine = iter(
                zip(*self.detail.predict(np.stack(x), np.column_stack([prev_gap, next_gap])))
            )
            x, d = zip(*local)
            wide = iter(zip(*self.local.predict(np.stack(x), np.stack(d))))
        res = []
        wt = np.array([0.68 if c in "cd" else 0.46 for c, n in BITS], dtype="f")
        for entry, other in zip(raw, alt):
            _, values = self.stack.read(entry, **self.base)
            agree = [v for v in other if len(v) == len(values)]
            seq = []
            for j, (p, m) in enumerate(values):
                px, mx = next(fine)
                mm, size, pp = next(wide)
                po = p.copy()
                po[1:] = p[1:] * 0.75 + px * 0.25
                mo = m * (1 - wt) + mx * wt
                if agree:
                    mt = np.mean([v[j][2] for v in agree], axis=0)
                    pt = np.mean([v[j][1][1:] for v in agree], axis=0)
                    pt /= max(float(pt.sum()), 0.01)
                else:
                    mt = mo
                    pt = po[1:]
                seq.append((po, mo, pt, mt, pp, mm, size))
            res.append(seq)
        return res, raw, detail

    def decode(self, seq, ctc, local, air, thr, prior, **policy):
        w = np.array([air if c == "/" else local for c, n in BITS], dtype="f")
        out = []
        for p, m, pt, mt, p2, m2, small in seq:
            q = p.copy()
            q[1:] = (0.8 * p[1:] + 0.2 * pt) * 0.76 + 0.24 * p2
            marks = ((1 - ctc) * m + ctc * mt) * (1 - w) + m2 * w
            if policy:
                from .policy import change

                q, marks = change(q, marks, p, m, pt, mt, p2, m2, small, **policy)
            out.append((q, marks))
        return self.stack.prior.read(out, prior, thr), out
