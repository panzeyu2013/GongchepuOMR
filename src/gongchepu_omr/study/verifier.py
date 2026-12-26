import cv2
import numpy as np
import paddle
from paddle import nn
from paddle.nn import functional as F

from ..layout import scan
from .files import BASE


def crop(g, x, y, scale=1.0, angle=0.0):
    t = cv2.getRotationMatrix2D((float(x), float(y)), angle, scale)
    t[:, 2] += [32 - x, 32 - y]
    return cv2.warpAffine(g, t, (64, 64), borderValue=255)


def windows(p, x, y):
    # Orient the small characters in the same direction as the diagonal pitch lane.
    sn = 0.54
    co = np.sqrt(1 - sn * sn)
    t = np.float32([[sn, co, x - 32 * (sn + co)], [-co, sn, y - 32 * (sn - co)]])
    return cv2.warpAffine(
        scan(p), t, (64, 64), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR, borderValue=255
    )


def inputs(imgs):
    x = np.stack([cv2.resize(im, (40, 40), interpolation=cv2.INTER_AREA) for im in imgs])
    return paddle.to_tensor(np.clip((248 - x.astype("f")) / 205, 0, 1)[:, None])


class Validate(nn.Layer):
    def __init__(self):
        super().__init__()

        def layer(a, b):
            return nn.Sequential(
                nn.Conv2D(a, b, 3, 2, 1, bias_attr=False), nn.BatchNorm2D(b), nn.ReLU()
            )

        self.net = nn.Sequential(
            layer(1, 16),
            layer(16, 32),
            layer(32, 48),
            nn.Flatten(),
            nn.Dropout(0.24),
            nn.Linear(48 * 5 * 5, 2),
        )

    def forward(self, x):
        return self.net(x)

    @classmethod
    def load(cls):
        net = cls()
        with np.load(BASE / "verify.npz", allow_pickle=False) as z:
            net.set_state_dict({k: paddle.to_tensor(z[k]) for k in net.state_dict()})
        net.eval()
        return net

    @paddle.no_grad()
    def score(self, crops):
        if not crops:
            return np.array([])
        self.eval()
        xs = [
            crop(im, 32 + u, 32 + v)
            for im in crops
            for u, v in [(0, 0), (-4, 0), (4, 0), (0, -4), (0, 4)]
        ]
        probs = F.softmax(self(inputs(xs)), axis=1).numpy()[:, 1]
        return np.mean(probs.reshape(-1, 5), axis=1)


def structure(img, score):
    """A separate small left component helps detect interjections. Veto isolated notes."""
    stats = cv2.connectedComponentsWithStats((img < 132).astype("uint8"), 8)[2][1:]
    parts = [
        (x, y, w, h, a)
        for x, y, w, h, a in stats
        if a > 35 and x > 0 and y > 0 and x + w < 64 and y + h < 64
    ]
    radical = any(
        9 <= w <= 20 and 8 <= h <= 19 and x + w / 2 < 28 and 14 <= y + h / 2 <= 42 and a >= 62
        for x, y, w, h, a in parts
    )
    body = any(h >= 24 and x + w / 2 > 22 and a > 125 for x, y, w, h, a in parts)
    if len(parts) < 2 or not body:
        return False, "单一笔形或越界"
    if score >= 0.5:
        return True, "小字分类通过"
    if radical and score > 0.15:
        return True, "左部小字形及右部主体"
    return False, "小字证据不足"
