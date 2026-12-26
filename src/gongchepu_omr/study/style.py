import numpy as np
import paddle
from paddle import nn
from paddle.nn import functional as F

from .detail import inputs
from .files import BASE

TYPES = "DBH"


NAMES = {
    "D": "叠腔候选",
    "B": "带腔候选",
    "H": "滑腔候选",
    "?": "下点待辨",
    "R": "连点待辨",
    "C": "撮腔候选",
}


class Style(nn.Layer):
    def __init__(self):
        super().__init__()

        def layer(a, b):
            return nn.Sequential(
                nn.Conv2D(a, b, 3, 2, 1, bias_attr=False), nn.BatchNorm2D(b), nn.ReLU()
            )

        self.net = nn.Sequential(
            layer(3, 16),
            layer(16, 28),
            layer(28, 40),
            layer(40, 48),
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(48 * 5 * 4, 3),
        )

    def forward(self, x):
        return self.net(x)

    @classmethod
    def load(cls):
        model = cls()
        with np.load(BASE / "style.npz", allow_pickle=False) as z:
            model.set_state_dict({k: paddle.to_tensor(z[k]) for k in model.state_dict()})
        model.eval()
        return model

    @paddle.no_grad()
    def predict(self, x, d):
        self.eval()
        result = []
        for j in range(0, len(x), 128):
            g = x[j : j + 128]
            result.append(
                F.softmax(self(inputs(g, d[j : j + 128], np.zeros(len(g), "f"))), axis=1).numpy()
            )
        return np.concatenate(result) if result else np.empty((0, 3))
