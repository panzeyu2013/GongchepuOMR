import cv2
import numpy as np
import paddle
from paddle import nn
from paddle.nn import functional as F

from ..wide.net import M
from ..wide.symbols import BITS, PITCHES
from .anchor import focus
from .common import BASE


def patch(s, seq, j):
    raw, prev_gap, next_gap = focus(s, seq, j)
    x = cv2.resize(raw, (48, 64), interpolation=cv2.INTER_AREA)
    return x, prev_gap, next_gap


def inputs(a, offset, dist):
    img = np.clip((249.0 - a.astype("f")) / 213, 0, 1) ** 0.76
    y = np.arange(64, dtype="f")[None, :] - 20 - offset[:, None]
    profile = (
        np.exp(-((y / 5) ** 2))
        - 0.5 * np.exp(-(((y - dist[:, 1:2] / 2) / 5) ** 2))
        - 0.5 * np.exp(-(((y + dist[:, :1] / 2) / 5) ** 2))
    )
    return np.stack([img, np.broadcast_to(profile[:, :, None], img.shape)], 1).astype("f")


class Local(nn.Layer):
    def __init__(self):
        super().__init__()

        def layer(a, b):
            return nn.Sequential(
                nn.Conv2D(a, b, 3, 2, 1, bias_attr=False), nn.BatchNorm2D(b), nn.ReLU()
            )

        self.layers = nn.Sequential(
            layer(2, 16),
            layer(16, 28),
            layer(28, 48),
            layer(48, 72),
            nn.Flatten(),
            nn.Linear(864, 168),
            nn.BatchNorm1D(168),
            nn.ReLU(),
            nn.Dropout(0.18),
            nn.Linear(168, M + 5 + len(PITCHES)),
        )

    def forward(self, x):
        a = self.layers(x)
        return a[:, :M], a[:, M : M + 5], a[:, M + 5 :]

    @classmethod
    def load(cls):
        model = cls()
        with np.load(BASE / "local.npz", allow_pickle=False) as f:
            model.set_state_dict({k: paddle.to_tensor(f[k]) for k in model.state_dict()})
        model.eval()
        return model

    @paddle.no_grad()
    def prob(self, x, d):
        self.eval()
        out = []
        for i in range(0, len(x), 256):
            v = x[i : i + 256]
            a, b, c = self(paddle.to_tensor(inputs(v, np.zeros(len(v), "f"), d[i : i + 256])))
            marks = F.sigmoid(a).numpy()
            dot = F.softmax(b, axis=1).numpy()
            for j, (ch, count) in enumerate(BITS):
                if ch == "c":
                    marks[:, j] = dot[:, 1]
                if ch == "d":
                    marks[:, j] = dot[:, 1 + count :].sum(1)
            out.append((marks, F.softmax(c, axis=1).numpy(), dot))
        return tuple(np.concatenate(v) for v in zip(*out))
