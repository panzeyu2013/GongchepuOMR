import cv2
import numpy as np
import paddle
from paddle import nn
from paddle.nn import functional as F

from ..wide.net import M
from ..wide.symbols import PITCHES
from .io import ROOT


def band(im, mat):
    m = mat.copy()
    m[:, 2] -= m[:, :2] @ np.array([40, 56], dtype="f")
    return cv2.warpAffine(
        im, m, (176, 536), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR, borderValue=255
    )


def patches(g, seq):
    loc = [round(t[0]) for t in seq]
    drift = 0
    for j, y in enumerate(loc):
        pre = 110 if j == 0 else y - loc[j - 1]
        post = 110 if j + 1 == len(loc) else loc[j + 1] - y
        # Estimate the centre of the note excluding outlying beats and neighbouring lyrics.
        mid = y + 56
        z = 88 + int(drift)
        _v, u = np.where(
            g[mid - min(pre // 2, 14) : mid + min(post // 2, 16), z - 26 : z + 27] < 132
        )
        if len(u) > 23:
            drift = np.clip(drift + 0.76 * (np.median(u) - 26), -30, 30)
        x = 88 + round(drift)
        box = g[mid - 48 : mid + 80, x - 58 : x + 58]
        yield cv2.resize(box, (64, 64), interpolation=cv2.INTER_AREA), [pre, post]


def encode(g, d, y):
    ink = np.clip((248 - g.astype("f")) / 208, 0, 1)
    pale = ink**0.65 * (1 - ink)
    h = np.arange(64, dtype="f")[None, :] - 24 - y[:, None]
    f = np.exp(-((h / 6) ** 2)) - 0.67 * (
        np.exp(-(((h + d[:, :1] * 0.5) / 6) ** 2)) + np.exp(-(((h - d[:, 1:] * 0.5) / 6) ** 2))
    )
    return paddle.to_tensor(
        np.stack([ink, pale * 2, np.broadcast_to(f[:, :, None], ink.shape)], 1).astype("f")
    )


class Local(nn.Layer):
    def __init__(self):
        super().__init__()

        def block(a, b, s=2, k=3):
            return nn.Sequential(
                nn.Conv2D(a, b, k, s, k // 2, bias_attr=False), nn.BatchNorm2D(b), nn.ReLU()
            )

        self.layers = nn.Sequential(
            block(3, 16, k=5),
            block(16, 32),
            block(32, 48),
            block(48, 64, 1),
            block(64, 80),
            nn.Flatten(),
            nn.Linear(80 * 4 * 4, 192),
            nn.ReLU(),
            nn.Dropout(0.17),
            nn.Linear(192, M + 1 + len(PITCHES)),
        )

    def forward(self, x):
        t = self.layers(x)
        return t[:, :M], t[:, M], t[:, M + 1 :]

    @classmethod
    def load(cls):
        q = cls()
        with np.load(ROOT / "local.npz", allow_pickle=False) as z:
            q.set_state_dict({k: paddle.to_tensor(z[k]) for k in q.state_dict()})
        q.eval()
        return q

    @paddle.no_grad()
    def predict(self, g, d):
        self.eval()
        out = []
        for j in range(0, len(g), 128):
            z = g[j : j + 128]
            a, b, c = self(encode(z, d[j : j + 128], np.zeros(len(z), "f")))
            out.append((F.sigmoid(a).numpy(), F.sigmoid(b).numpy(), F.softmax(c, axis=1).numpy()))
        return tuple(np.concatenate(t) for t in zip(*out))
