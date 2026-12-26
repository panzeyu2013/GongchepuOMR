import cv2
import numpy as np

from .chips import chip
from .common import BASE
from .inserts import Insert, expanded, reduced


def potential(g):
    # A narrow diagonal line can contain two tiny sung characters on top of one another.
    # Locate a plausible small beat immediately *right* of a dense printed character.
    dark = (g < 119).astype(np.uint8)
    pale = ((g < 226) & (cv2.dilate(dark, np.ones((3, 3), np.uint8)) == 0)).astype(np.uint8)
    for typ, mask in enumerate([dark, pale]):
        _n, lab, stats, _centers = cv2.connectedComponentsWithStats(mask, 8)
        for j, (x, y, w, h, a) in enumerate(stats[1:].tolist(), 1):
            if not 65 <= x <= 145 or not 70 <= y <= 335:
                continue
            if a < 22 or a > 180 or min(w, h) < 5 or w > 19 or h > 19:
                continue
            if typ and w < 9:
                continue
            u = x + w // 2
            v = y + h // 2
            region = dark[v - 21 : v + 30, x - 49 : x - 2]
            if region.sum() < 150:
                continue

            # A note usually sits between neighbours in a vertical chain in this view.
            small = np.where(lab[y : y + h, x : x + w] == j, g[y : y + h, x : x + w], 255).astype(
                "uint8"
            )
            yield u, v, w, h, a, typ, chip(small)


class Inserts:
    def __init__(self, classifier):
        self.shape = classifier
        self.first = Insert.load()
        self.second = Insert.load(BASE / "small.npz")

    def search(self, keys):
        gs = [expanded(k) for k in keys]
        candidates = [list(potential(g)) for g in gs]
        batch = [z[-1] for arr in candidates for z in arr]
        if not batch:
            return [[] for g in gs]
        labels = iter(self.shape.predict(batch))
        ids = [i for i, t in enumerate(candidates) if t]
        a = [reduced(gs[i]) for i in ids]
        primary = self.first.search(a)
        second = self.second.search(a)
        # A slightly smaller view covers characters with strokes extending outside the standard box.
        mat = cv2.getRotationMatrix2D((94, 220), 0, 0.90)
        scaled = self.first.search(
            [reduced(cv2.warpAffine(gs[i], mat, (192, 400), borderValue=255)) for i in ids]
        )
        out = [[] for g in gs]
        for i, original, two, small in zip(ids, primary, second, scaled):
            bank = []
            for u, v, _w, _h, _area, pale, _z in candidates[i]:
                probs = next(labels)
                c = str(probs.argmax() + 1)
                score = float(probs.max())
                if c not in ("134" if pale else "26") or score < 0.6:
                    continue
                bank.append((u, v, c, score))
            for u, v, c, score in sorted(bank, key=lambda t: t[1]):
                if c == "6" and any(
                    abs(xx - u) < 12 and 8 < v - yy < 43 and b in "1234" for xx, yy, b, s in bank
                ):
                    continue
                opts = []
                for j, arr in enumerate([original, two, small]):
                    for x, y, m, p, _pm in arr:
                        if j == 2:
                            x = round(94 + (x - 94) / 0.9)
                            y = round(220 + (y - 220) / 0.9)
                        if not 36 <= x <= 128 or not 16 <= u - x <= 42 or not -15 <= y - v <= 23:
                            continue
                        if p > 0.60:
                            opts.append((j, x, y, m, p))
                if not opts:
                    continue
                side = any(
                    abs(xx - u) < 12 and 8 < yy - v < 43 and b == "6" for xx, yy, b, s in bank
                )
                mark = c + ("6" if side and c != "6" else "")
                if any("5" in m for j, x, y, m, p in opts):
                    # Bottom plate can extend under the glyph.
                    g = gs[i][v + 13 : v + 49, u - 38 : u + 34]
                    if (g < 214).sum(axis=1).max(initial=0) > 30:
                        mark = "".join(sorted(mark + "5"))
                credibility = max(p for j, x, y, m, p in opts)
                if credibility < 0.90:
                    continue
                if len(opts) < 2 and (credibility < 0.95 or c not in opts[0][3]):
                    continue
                x = int(np.median([a[1] for a in opts]))
                y = int(np.median([a[2] for a in opts]))
                # Suppress close sequences of ordinary pitched notes. Require a tall character or
                # two stacked components and a dense central body, as on the development insert.
                core = (gs[i][y - 28 : y + 28, x - 25 : x + 23] < 119).astype(np.uint8)
                parts = cv2.connectedComponentsWithStats(
                    cv2.dilate(core, np.ones((3, 4), np.uint8)), 8
                )[2][1:]
                tall = any(w >= 24 and h >= 32 for a, b, w, h, area in parts if area > 240)
                if not (tall or (side and core.sum() > 410)):
                    continue
                if any(abs(y - yy) < 27 for xx, yy, *rest in out[i]):
                    continue
                out[i].append((x, y, mark, credibility, score))
        return out
