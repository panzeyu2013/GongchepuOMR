import paddle
from paddle import nn


class WordMarks(nn.Layer):
    def __init__(self):
        super().__init__()

        def layer(i, j):
            return nn.Sequential(
                nn.Conv2D(i, j, 3, 2, 1, bias_attr=False), nn.BatchNorm2D(j), nn.ReLU()
            )

        self.seq = nn.Sequential(
            layer(1, 12),
            layer(12, 20),
            layer(20, 32),
            layer(32, 48),
            nn.Flatten(),
            nn.Dropout(0.24),
            nn.Linear(48 * 3 * 4, 9),
        )

    def forward(self, x):
        return self.seq(x)

    @paddle.no_grad()
    def probabilities(self, x):
        self.eval()
        return nn.functional.sigmoid(self(paddle.to_tensor(x[:, None]))).numpy()
