import cv2
import numpy as np
import paddle
from paddle import nn
from paddle.nn import functional as F

from .common import BASE


class Chip(nn.Layer):
    def __init__(self):
        super().__init__()

        def conv(a, b):
            return nn.Sequential(
                nn.Conv2D(a, b, 3, 2, 1, bias_attr=False), nn.BatchNorm2D(b), nn.ReLU()
            )

        self.layers = nn.Sequential(
            conv(1, 12),
            conv(12, 24),
            conv(24, 32),
            nn.Flatten(),
            nn.Dropout(0.14),
            nn.Linear(512, 7),
        )

    def forward(self, x):
        return self.layers(x)

    @classmethod
    def load(cls):
        net = cls()
        with np.load(BASE / "chip.npz", allow_pickle=False) as f:
            net.set_state_dict({k: paddle.to_tensor(f[k]) for k in net.state_dict()})
        net.eval()
        return net

    @paddle.no_grad()
    def predict(self, x):
        return F.softmax(self(paddle.to_tensor(np.stack(x)[:, None])), axis=1).numpy()


def chip(s, angle=0.0, scale=1, dx=0, dy=0):
    h, w = s.shape
    mat = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale * min(1.0, 29 / max(w, h)))
    mat[:, 2] += [16 - w / 2 + dx, 16 - h / 2 + dy]
    return (255.0 - cv2.warpAffine(s, mat, (32, 32), borderValue=255).astype("f")) / 255.0


def isolated(img):
    # Separate strong and faint print to keep a dark corner distinct from a touching bar.
    dark = (img < 95).astype(np.uint8)
    pale = ((img < 233) & (cv2.dilate(dark, np.ones((3, 3), np.uint8)) == 0)).astype(np.uint8)
    for typ, mask in enumerate([dark, pale]):
        _n, lbl, info, _centers = cv2.connectedComponentsWithStats(mask, 8)
        for i, (x, y, w, h, area) in enumerate(info[1:], 1):
            if x < 1 or y < 2 or area < 23 or w < 5 or h < 4 or w > 90 or h > 29 or area > 510:
                continue
            if typ == 0 and (w > 24 or h > 22):
                continue
            if typ == 1 and ((w > 29 and (w < 36 or w < h * 3.2)) or (w < 11 or h < 7) and w < 36):
                continue
            u, v = x + w // 2, y + h // 2
            if not 8 <= u <= 89 or not 13 <= v <= 103:
                continue
            g = np.where(lbl[y : y + h, x : x + w] == i, img[y : y + h, x : x + w], 255).astype(
                "uint8"
            )
            yield u, v, w, h, area, typ, chip(g)


def interpret(crops, net):
    boxes = [list(isolated(x)) for x in crops]
    batch = [b[-1] for bs in boxes for b in bs]
    if not batch:
        return [[] for _ in boxes]
    out = iter(net.predict(batch))
    result = []
    for bs in boxes:
        cand = []
        for x, y, w, h, _size, pale, _z in bs:
            prob = next(out)
            c = str(prob.argmax() + 1)
            score = float(max(prob))
            if score < 0.57 or c not in ("13457" if pale else "26"):
                continue
            if c in "1234" and y > 78:
                continue
            if c in "67" and y < 40:
                continue
            if c == "5" and (w < 36 or y < 35):
                continue
            if c != "5" and x > 72:
                continue
            if c == "2" and (w > 17 or h > 16):
                continue
            cand.append((c, x, y, score))
        result.append(cand)
    return result
