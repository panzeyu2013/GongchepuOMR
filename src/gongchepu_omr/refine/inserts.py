import cv2
import numpy as np
import paddle
from paddle import nn
from paddle.nn import functional as F

from ..layout import scan
from .common import BASE, get
from .words import decode


def expanded(k):
    mat = get(k, "transforms").copy()
    mat[:, 2] -= 32 * mat[:, 0]
    return cv2.warpAffine(
        scan(k[0]), mat, (192, 400), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=255
    )


def reduced(g):
    return np.clip(
        (
            250.0
            - cv2.resize(
                g, (g.shape[1] // 2, g.shape[0] // 2), interpolation=cv2.INTER_AREA
            ).astype("f")
        )
        / 205,
        0,
        1,
    )


class Insert(nn.Layer):
    def __init__(self):
        super().__init__()

        def conv(a, b, k=3, s=1):
            return nn.Sequential(
                nn.Conv2D(a, b, k, s, 0, bias_attr=False), nn.BatchNorm2D(b), nn.ReLU()
            )

        self.net = nn.Sequential(
            conv(1, 14, 4, 2),
            conv(14, 24, 3, 2),
            conv(24, 32),
            conv(32, 64, (5, 7)),
            nn.Dropout(0.15),
            nn.Conv2D(64, 9, 1),
        )

    def forward(self, x):
        return self.net(x)

    @classmethod
    def load(cls, path=None):
        net = cls()
        with np.load(path or BASE / "inserts.npz", allow_pickle=False) as f:
            net.set_state_dict({k: paddle.to_tensor(f[k]) for k in net.state_dict()})
        net.eval()
        return net

    @paddle.no_grad()
    def search(self, windows):
        self.eval()
        probs = F.sigmoid(self(paddle.to_tensor(np.stack(windows)[:, None]))).numpy()
        results = []
        for p in probs:
            scores = p[0].copy()
            scores[:5] = 0
            candidates = []
            for _ in range(6):
                y, x = np.unravel_index(scores.argmax(), scores.shape)
                if scores[y, x] < 0.38:
                    break
                center = (int(x * 8 + 27), int(y * 8 + 31))
                q = p[:, y, x]
                tag = decode(q, 0.38, 0.45)
                if tag:
                    candidates.append((*center, tag, float(q[0]), float(max(q[1:]))))
                scores[max(0, y - 4) : y + 5, max(0, x - 4) : x + 5] = 0
            results.append(candidates)
        return results
