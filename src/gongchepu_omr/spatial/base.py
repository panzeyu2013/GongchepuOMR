import json

import cv2
import numpy as np

from ..column.align import image
from ..column.io import ROOT as COLUMN
from ..column.policy import AUG, combine, view
from ..column.preprocess import norm
from ..layout import scan
from ..wide.net import decode, probabilities
from .io import cut


def settings():
    conf = json.loads((COLUMN / "config.json").read_text(encoding="utf-8"))
    conf.update(json.loads((COLUMN / "policy.json").read_text(encoding="utf-8")))
    return conf


def trace(p, m, scale, offset=0):
    seq = []
    for _, _, t, _, marks in decode(p, m):
        prob = p[t, 1:]
        seq.append((float(scale * t + offset), prob / max(float(prob.sum()), 0.001), marks))
    return seq


def straight(model, items):
    if not items:
        return {}
    k0 = items[0][0]
    im = scan(k0[0])
    conf = settings()
    n = conf.pop("views")
    blend = conf.pop("blend")
    mats = [view(mat, a) for k, mat in items for a in AUG[:n]]
    sig, raw, _ = model.observe(im, [image(im, m) for m in mats], mats)
    data = {}
    for i, (k, _mat) in enumerate(items):
        sigs = sig[i * n : (i + 1) * n]
        seq = combine(sigs, n, blend)
        pred, vals = model.decode(seq, **conf)
        ys = [float(z[0]) for z in raw[i * n][0]]
        data[k] = (
            ys,
            [(p[1:], m, float(a[-1])) for (p, m), a in zip(vals, seq)],
            pred,
            [len(s) for s in sigs],
        )
    return data


def shear(im, delta, width=96):
    return cv2.warpAffine(
        im, np.float32([[1, -delta, 55 * delta], [0, 1, 0]]), (width, im.shape[0]), borderValue=255
    )


def narrow(model, items):
    a = [cut(k, m, 0, 0, 96, 448) for k, m in items]
    angles = (0, -0.13, 0.13, -0.22, 0.22)
    inputs = [norm(shear(x, d)) for x in a for d in angles]
    pred = [trace(p, m, 448 / 61) for p, m in probabilities(model.extra, inputs)]
    return {k: pred[i * len(angles) : (i + 1) * len(angles)] for i, (k, _) in enumerate(items)}
