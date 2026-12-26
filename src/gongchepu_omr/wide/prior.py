import json
import math

import numpy as np

from .pages import BASE
from .symbols import BITS, PITCHES, canon


class Prior:
    def __init__(self):
        self.counts = json.loads((BASE / "prior.json").read_text(encoding="utf8"))
        self.total = {k: sum(v.values()) for k, v in self.counts.items()}

    def value(self, cat, a, b):
        key = cat + a
        base = (self.counts[cat + "*"].get(b, 0) + 0.1) / (self.total[cat + "*"] + 40)
        return math.log(
            (self.counts.get(key, {}).get(b, 0) + 30 * base) / (self.total.get(key, 0) + 30)
        )

    def path(self, candidates, cat, weight):
        if weight == 0:
            return [max(row, key=row.get) for row in candidates]
        paths = {"^": (0, [])}
        for opts in [*candidates, {"$": 0}]:
            paths = {
                b: max(
                    (v + obs + weight * self.value(cat, a, b), seq + [b])
                    for a, (v, seq) in paths.items()
                )
                for b, obs in opts.items()
            }
        return paths["$"][1][:-1]

    def read(self, rows, weight=0.2, threshold=0.5):
        notes = []
        marks = []
        for p, m in rows:
            notes.append(
                {PITCHES[j]: math.log(float(p[j + 1]) + 1e-12) for j in np.argsort(-p[1:])[:3]}
            )
            odds = np.log(np.maximum(m, 1e-7) / np.maximum(1 - m, 1e-7)) - math.log(
                threshold / (1 - threshold)
            )
            on = odds >= 0
            uncertain = np.argsort(abs(odds))[:3]
            opts = {}
            for k in range(8):
                z = on.copy()
                for j, index in enumerate(uncertain):
                    if k >> j & 1:
                        z[index] = not z[index]
                s = canon(c for (c, n), b in zip(BITS, z) if b)
                if any(z[i] and s.count(c) < n for i, (c, n) in enumerate(BITS)):
                    continue
                opts[s] = max(opts.get(s, -1e9), float(odds[z].sum()))
            if not opts:
                opts[canon(c for (c, n), b in zip(BITS, on) if b)] = 0.0
            marks.append(opts)
        return tuple(zip(self.path(notes, "n", weight), self.path(marks, "m", weight)))
