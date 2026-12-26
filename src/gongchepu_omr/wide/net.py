import itertools

import cv2
import numpy as np
import paddle
from paddle import nn
from paddle.nn import functional as F

from .symbols import BITS, PITCHES, canon

N = len(PITCHES) + 1


M = len(BITS)


W, H = 48, 196


def normalize(strip):
    x = np.clip((250.0 - strip.astype("f")) / 205.0, 0, 1)
    x[:, :5] *= 0.2
    x[:, -5:] *= 0.3
    return cv2.resize(x, (W, H), interpolation=cv2.INTER_AREA)


class Joint(nn.Layer):
    def __init__(self):
        super().__init__()

        def block(a, b, k=3, s=1, p=1):
            return nn.Sequential(
                nn.Conv2D(a, b, k, s, p, bias_attr=False), nn.BatchNorm2D(b), nn.ReLU()
            )

        self.layers = nn.Sequential(
            block(1, 16, 5, 2, 2),
            block(16, 32, s=2),
            block(32, 48, s=(1, 2)),
            block(48, 64, s=(1, 2)),
            block(64, 96, (3, 3), 1, (1, 0)),
            block(96, 128, (3, 1), 1, (1, 0)),
            nn.Dropout(0.12),
            nn.Conv2D(128, N + M, 1),
        )
        self.layers[-1].bias.set_value(np.array([2.0] + [0.0] * (N - 1) + [-2.8] * M, dtype="f"))

    def forward(self, x):
        out = self.layers(x).squeeze(-1).transpose([0, 2, 1])
        return out[:, :, :N], out[:, :, N:]

    @classmethod
    def load(cls, path):
        net = cls()
        with np.load(path, allow_pickle=False) as z:
            if z["pitches"].tolist() != list(PITCHES) or z["bits"].tolist() != [
                k + str(n) for k, n in BITS
            ]:
                raise ValueError("模型字表或记号定义有变")
            net.set_state_dict({k: paddle.to_tensor(z[k]) for k in net.state_dict()})
        net.eval()
        return net


def decode(p, m, threshold=0.5):
    best = p.argmax(-1)
    cuts = np.where(np.r_[True, best[1:] != best[:-1], True])[0]
    result = []
    for i, j in itertools.pairwise(cuts):
        k = best[i]
        if not k:
            continue
        t = i + p[i:j, k].argmax()
        mark = canon(c for (c, n), a in zip(BITS, m[t]) if a >= threshold)
        result.append((PITCHES[k - 1], mark, int(t), float(p[t, k]), m[t]))
    return result


@paddle.no_grad()
def probabilities(net, images, batch=64):
    net.eval()
    out = []
    for start in range(0, len(images), batch):
        p, m = net(paddle.to_tensor(np.stack(images[start : start + batch])[:, None]))
        out.extend(zip(F.softmax(p, axis=-1).numpy(), F.sigmoid(m).numpy()))
    return out
