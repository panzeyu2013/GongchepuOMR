import cv2
import numpy as np
import paddle
from paddle import nn
from paddle.nn import functional as F

from .io import ROOT


def region(im, x, y):
    return cv2.resize(im[y - 94 : y + 66, x + 12 : x + 172], (64, 64), interpolation=cv2.INTER_AREA)


def inputs(g):
    ink = np.clip((248.0 - g.astype("f")) / 205, 0, 1)
    yy, xx = np.mgrid[:64, :64].astype("f") / 32 - 1
    return paddle.to_tensor(
        np.stack([ink, np.broadcast_to(xx, ink.shape), np.broadcast_to(yy, ink.shape)], 1)
    )


class Locator(nn.Layer):
    def __init__(self):
        super().__init__()

        def block(i, o, s=1):
            return nn.Sequential(
                nn.Conv2D(i, o, 3, s, 1, bias_attr=False), nn.BatchNorm2D(o), nn.ReLU()
            )

        self.net = nn.Sequential(
            block(3, 16, 2), block(16, 24, 2), block(24, 32), block(32, 48), block(48, 48)
        )
        self.heat = nn.Conv2D(48, 1, 1)
        self.yes = nn.Sequential(
            block(48, 32, 2), nn.Flatten(), nn.Dropout(0.23), nn.Linear(32 * 8 * 8, 1)
        )

    def forward(self, x):
        h = self.net(x)
        return paddle.flatten(self.heat(h), 1), self.yes(h).squeeze(-1)

    @classmethod
    def load(cls):
        q = cls()
        with np.load(ROOT / "start.npz", allow_pickle=False) as z:
            q.set_state_dict({k: paddle.to_tensor(z[k]) for k in q.state_dict()})
        q.eval()
        return q

    @paddle.no_grad()
    def predict(self, x):
        self.eval()
        out = []
        for i in range(0, len(x), 128):
            a, b = self(inputs(x[i : i + 128]))
            out.append((F.softmax(a, axis=1).numpy().reshape(-1, 16, 16), F.sigmoid(b).numpy()))
        return tuple(np.concatenate(t) for t in zip(*out))
