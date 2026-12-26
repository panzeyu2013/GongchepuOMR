import cv2
import numpy as np
import paddle
from paddle import nn
from paddle.nn import functional as F

from ..wide.net import M
from ..wide.symbols import PITCHES
from .io import ROOT, cut

W, H = 56, 80


P = len(PITCHES)


def context(k, mat):
    return cut(k, mat, -150, -70, 400, 700)


def track(img, ys):
    """Update the centre from central dark strokes. Never use pitch labels for tracing."""
    prev = 48.0
    vx = 0.0
    result = []
    for j, t in enumerate(ys):
        y = round(t)
        pre = min(14, round((t - ys[j - 1]) * 0.44)) if j else 14
        post = min(15, round((ys[j + 1] - t) * 0.44)) if j + 1 < len(ys) else 15
        step = min(1.7, max(0.6, (t - ys[j - 1]) / 39)) if j else 0
        pred = round(np.clip(prev + vx * step, -74, 162))
        _, xx = np.where(img[y + 70 - pre : y + 71 + post, pred + 122 : pred + 179] < 130)
        x = pred + 0.90 * (np.median(xx) - 28) if len(xx) >= 16 else pred
        if j:
            vx = np.clip(0.55 * vx + 0.45 * (x - prev) / step, -12, 12)
        prev = float(np.clip(x, -78, 168))
        result.append((round(prev), y))
    return result


def window(g, xy):
    x, y = xy
    r = g[y + 22 : y + 182, x + 94 : x + 206]
    assert r.shape == (160, 112), (xy, r.shape)
    return cv2.resize(r, (W, H), interpolation=cv2.INTER_AREA)


def encode(x):
    a = np.clip((247 - x.astype("f")) / 208, 0, 1)
    return paddle.to_tensor(np.stack([a, a * (1 - a) * 3], axis=1))


class Step(nn.Layer):
    def __init__(self):
        super().__init__()

        def block(i, j, s=2, k=3):
            return nn.Sequential(
                nn.Conv2D(i, j, k, s, k // 2, bias_attr=False), nn.BatchNorm2D(j), nn.ReLU()
            )

        self.body = nn.Sequential(
            block(2, 16, k=5),
            block(16, 32),
            block(32, 48),
            block(48, 64, 1),
            block(64, 80),
            nn.Flatten(),
            nn.Linear(80 * 5 * 4, 224),
            nn.ReLU(),
            nn.Dropout(0.17),
            nn.Linear(224, 2 * P + 3 + M),
        )

    def forward(self, x):
        z = self.body(x)
        return (
            z[:, :P],
            z[:, P : 2 * P],
            z[:, 2 * P],
            z[:, 2 * P + 1],
            z[:, 2 * P + 2],
            z[:, 2 * P + 3 :],
        )

    @paddle.no_grad()
    def predict(self, imgs):
        self.eval()
        out = []
        for j in range(0, len(imgs), 144):
            p, q, more, dist, tiny, m = self(encode(imgs[j : j + 144]))
            out.append(
                tuple(
                    t.numpy()
                    for t in [
                        F.softmax(p, 1),
                        F.softmax(q, 1),
                        F.sigmoid(more),
                        dist * 25 + 37,
                        F.sigmoid(tiny),
                        F.sigmoid(m),
                    ]
                )
            )
        return tuple(np.concatenate(t) for t in zip(*out))

    @classmethod
    def load(cls):
        obj = cls()
        with np.load(ROOT / "step.npz", allow_pickle=False) as d:
            obj.set_state_dict({k: paddle.to_tensor(d[k]) for k in obj.state_dict()})
        obj.eval()
        return obj
