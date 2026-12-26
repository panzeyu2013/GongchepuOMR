import cv2
import numpy as np
import paddle
from paddle import nn

from .pages import BASE


def features(d):
    # Big glyph and beginning of its diagonal music lane. Both sizes fixed.
    lyric = d["lyrics"]
    raw = d["strips"][:, :96]
    left = np.stack([cv2.resize(a, (32, 32), interpolation=cv2.INTER_AREA) for a in lyric])
    right = np.stack([cv2.resize(a, (32, 32), interpolation=cv2.INTER_AREA) for a in raw])
    return np.clip((245 - np.stack([left, right], 1).astype("f")) / 190, 0, 1)


class Gate(nn.Layer):
    def __init__(self):
        super().__init__()

        def layer(i, j):
            return nn.Sequential(
                nn.Conv2D(i, j, 3, 2, 1, bias_attr=False), nn.BatchNorm2D(j), nn.ReLU()
            )

        self.seq = nn.Sequential(
            layer(2, 12),
            layer(12, 20),
            layer(20, 32),
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(512, 2),
        )

    def forward(self, x):
        return self.seq(x)

    @classmethod
    def load(cls):
        net = cls()
        with np.load(BASE / "gate.npz", allow_pickle=False) as z:
            net.set_state_dict({k: paddle.to_tensor(z[k]) for k in net.state_dict()})
        net.eval()
        return net

    @paddle.no_grad()
    def probabilities(self, x):
        self.eval()
        return nn.functional.softmax(self(paddle.to_tensor(x)), axis=1).numpy()[:, 1]
