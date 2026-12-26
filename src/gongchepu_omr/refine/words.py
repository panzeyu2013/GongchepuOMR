import cv2
import numpy as np
import paddle

from ..layout import scan
from ..wide.wordmarks import WordMarks
from .common import BASE


def norm(x):
    return np.clip(
        (251 - cv2.resize(x, (60, 48), interpolation=cv2.INTER_AREA).astype("f")) / 210, 0, 1
    )


def decode(q, b=0.5, m=0.5):
    return "".join(str(j) for j, v in enumerate(q[1:], 1) if v > m) if q[0] > b else ""


def load():
    net = WordMarks()
    with np.load(BASE / "words.npz", allow_pickle=False) as f:
        net.set_state_dict({k: paddle.to_tensor(f[k]) for k in net.state_dict()})
    net.eval()
    return net


def word_crop(p, x, y):
    return scan(p)[y - 52 : y + 60, x + 19 : x + 135]
