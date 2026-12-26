import numpy as np

from ..layout import page, scan
from ..wide.pages import rectify


def sites(p):
    im = scan(p)
    for a in page(p)["info"].reshape(3, 18, 5):
        _, c, _, x, y = map(int, a[-1])
        step = round((y - int(a[0, 4])) / 17)
        x = int(np.median(a[-4:, 3]))
        area = im[y + 36 : y + 156, x - 51 : x + 52]
        dark = area < 131
        counts = dark.sum(1)
        centers = np.arange(36, 36 + len(counts))
        # Search around one line spacing below the last nominal row. Keep the expected gap clear.
        choices = np.arange(step - 19, step + 21)
        d = centers[None, :] - choices[:, None]
        v = (
            ((abs(d) < 37) @ counts)
            - ((abs(d) > 39) & (abs(d) < 49)) @ counts
            - 0.4 * (choices - step) ** 2
        )
        off = int(choices[v.argmax()])
        yy = y + off
        view = im[yy - 40 : yy + 41, x - 52 : x + 53]
        _dy, dx = np.where(view < 131)
        xx = x + int(np.clip(np.mean(dx) - 52, -16, 16)) if len(dx) > 15 else x
        g, m = rectify(im, xx, yy)
        evidence = [
            len(dx),
            int((g[25:95, 22:74] < 142).sum()),
            int((im[yy - 38 : yy + 27, xx + 65 : xx + 116] < 144).sum()),
            off,
        ]
        yield (p, c, 19, xx, yy), evidence, g, m
