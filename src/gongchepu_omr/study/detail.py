import cv2
import numpy as np
import paddle
from paddle import nn
from paddle.nn import functional as F

from ..refine.anchor import focus
from ..wide.net import M
from ..wide.symbols import BITS, PITCHES
from .files import BASE


def extract(strip, seq, j):
    g, prev_gap, next_gap = focus(strip, seq, j)
    return cv2.resize(g[:112, 5:93], (56, 72), interpolation=cv2.INTER_AREA), prev_gap, next_gap


def inputs(img, gaps, offset):
    ink = np.clip((248.0 - img.astype("f")) / 215, 0, 1)
    # Distinguish faint printing from black strokes at the same position.
    faint = np.minimum(ink * 3.0, 1.0) * (1 - ink)
    y = np.arange(72, dtype="f")[None, :] - 25.2 - offset[:, None]
    pos = (
        np.exp(-((y / 6) ** 2))
        - 0.65 * np.exp(-(((y + gaps[:, :1] * 0.64) / 6) ** 2))
        - 0.65 * np.exp(-(((y - gaps[:, 1:] * 0.64) / 6) ** 2))
    )
    return paddle.to_tensor(
        np.stack((ink, faint, np.broadcast_to(pos[:, :, None], img.shape)), 1).astype("f")
    )


class Detail(nn.Layer):
    def __init__(self):
        super().__init__()

        def block(a, b, k=3, s=2):
            return nn.Sequential(
                nn.Conv2D(a, b, k, s, k // 2, bias_attr=False), nn.BatchNorm2D(b), nn.ReLU()
            )

        self.body = nn.Sequential(
            block(3, 16, 5),
            block(16, 32),
            block(32, 48),
            block(48, 64, 3, 1),
            block(64, 80),
            nn.Flatten(),
            nn.Linear(80 * 5 * 4, 192),
            nn.ReLU(),
            nn.Dropout(0.19),
            nn.Linear(192, len(PITCHES) + M + 5),
        )

    def forward(self, x):
        y = self.body(x)
        return y[:, :M], y[:, M : M + 5], y[:, M + 5 :]

    @classmethod
    def load(cls):
        net = cls()
        with np.load(BASE / "detail.npz", allow_pickle=False) as z:
            net.set_state_dict({k: paddle.to_tensor(z[k]) for k in net.state_dict()})
        net.eval()
        return net

    @paddle.no_grad()
    def predict(self, x, d):
        self.eval()
        results = []
        for i in range(0, len(x), 160):
            seg = x[i : i + 160]
            a, b, c = self(inputs(seg, d[i : i + 160], np.zeros(len(seg), "f")))
            marks = F.sigmoid(a).numpy()
            shape = F.softmax(b, axis=1).numpy()
            for j, (code, n) in enumerate(BITS):
                if code in "cd":
                    marks[:, j] = shape[:, 1] if code == "c" else shape[:, 1 + n :].sum(axis=1)
            results.append((F.softmax(c, axis=1).numpy(), marks))
        return tuple(np.concatenate(x) for x in zip(*results))
