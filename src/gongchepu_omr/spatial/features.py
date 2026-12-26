import numpy as np

from ..wide.net import probabilities
from .base import trace
from .lane import lane, norm
from .step import context, track, window


def broad(net, items):
    inputs = [norm(img, a) for k, mat in items for img in [lane(k, mat)] for a in (0, 0.11, -0.11)]
    peaks = [trace(p, m, 432 / 61, -12) for p, m in probabilities(net, inputs)]
    return {k: peaks[i * 3 : i * 3 + 3] for i, (k, _) in enumerate(items)}


def peaks(ys, hypotheses):
    # Cluster new ink anchors separately from original peaks, to avoid merging identical notes.
    values = [[] for _ in ys]
    others = []
    for i, h in enumerate(hypotheses):
        taken = set()
        for y, p, m in h:
            best = min(range(len(ys)), key=lambda t: abs(ys[t] - y), default=-1)
            if best >= 0 and abs(ys[best] - y) < 14 and best not in taken:
                values[best].append((i, y, p, m))
                taken.add(best)
            elif 4 < y < 420 and (best < 0 or abs(ys[best] - y) > 15):
                others.append((i, y, p, m))
    groups = []
    for row in sorted(others, key=lambda v: v[1]):
        if not groups or row[1] - groups[-1][0][1] > 14:
            groups.append([])
        if row[0] not in {q[0] for q in groups[-1]}:
            groups[-1].append(row)
    new = {}
    for group in groups:
        y = round(float(np.median([r[1] for r in group])))
        if len(group) > 1:
            new[y] = group
    return values, new


def small_features(net, ims):
    x = np.stack(ims)
    # Keep the host centred and vary the width of the neighbouring context.
    together = [x, np.roll(x, 2, axis=2), np.roll(x, -2, axis=2)]
    together[1][:, :, :2] = 255
    together[2][:, :, -2:] = 255
    return tuple(
        a.reshape(3, len(x), *a.shape[1:]).mean(axis=0)
        for a in net.predict(np.concatenate(together))
    )


def evidence(items, one, two, base, narrow):
    if not items:
        return {}
    wide = broad(one, items)
    patches = []
    meta = []
    for k, mat in items:
        ys, _vals, _pred, _count = base[k]
        found, alt = peaks(ys, wide[k] + narrow[k])
        g = context(k, mat)
        xy = track(g, ys)
        candidates = []
        for i, (pair, grp) in enumerate(zip(xy, found)):
            candidates.append((i, pair, grp))
        for y, grp in alt.items():
            prev = [u for u in ys if u < y]
            nxt = [u for u in ys if u > y]
            pair = track(g, prev + [y] + nxt[:1])[len(prev)]
            candidates.append((-1, pair, grp))
        for idx, (x, y), grp in candidates:
            patches.append(window(g, (x, y)))
            meta.append((k, idx, x, y, grp))
    result = {k: [] for k, mat in items}
    if not patches:
        return result
    for (k, idx, x, y, grp), local in zip(meta, zip(*small_features(two, patches))):
        typ = {}
        for tag, f in [("wide", lambda j: j < 3), ("narrow", lambda j: j >= 3)]:
            hit = [z for z in grp if f(z[0])]
            if hit:
                typ[tag] = (
                    len(hit),
                    np.mean([z[2] for z in hit], 0),
                    np.mean([z[3] for z in hit], 0),
                )
        result[k].append((idx, x, y, typ, local))
    return result
