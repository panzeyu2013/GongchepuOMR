import cv2
import numpy as np

from .chips import Chip, interpret
from .words import decode, load, norm, word_crop


def chips_at_word(candidates):
    # Word-level signs can stack. A head can have a side and a bar but never two heads.
    top = [z for z in candidates if z[0] in "1234" and z[3] > 0.88]
    if len(top) != 1:
        return []
    head = top[0]
    _ch, x, y, _sc = head
    pile = [head]
    for c, u, v, s in candidates:
        if c not in "567" or s < 0.89:
            continue
        if c == "5" and abs(x - u) < 32 and 7 <= v - y <= 60:
            pile.append((c, u, v, s))
        if c != "5" and abs(x - u) < 17 and 10 <= v - y <= 53:
            pile.append((c, u, v, s))
    return pile


class Beats:
    def __init__(self):
        self.word = load()
        self.chip = Chip.load()

    def read(self, p, info, gate, best):
        imgs = [word_crop(p, int(x), int(y)) for _, _, _, x, y in info]
        probs = self.word.probabilities(np.stack([norm(g) for g in imgs]))
        # Only re-centre around marks where there is little other score ink.
        runs = []
        areas = []
        ids = []
        shifted = []
        for i, (g, q, cs) in enumerate(zip(imgs, probs, interpret(imgs, self.chip))):
            area = int((g[10:90, 22:101] < 95).sum())
            areas.append(area)
            pile = chips_at_word(cs)
            runs.append(pile)
            if not pile or area > 185 or (q[0] < 0.35 and gate[i] > 0.16):
                continue
            ch, x, y, s = pile[0]
            if s < 0.97 or (q[0] < 0.35 and (area > 98 or ch not in "134")):
                continue
            offset = np.array([[1, 0, 26.0 - x], [0, 1, 44.0 - y]])
            centered = cv2.warpAffine(g, offset, (116, 112), borderValue=255)
            ids.append(i)
            shifted.append(norm(centered))
        votes = dict(zip(ids, self.word.probabilities(np.stack(shifted)))) if ids else {}
        outputs = []
        for i, (q, pile, area) in enumerate(zip(probs, runs, areas)):
            raw = decode(q, 0.7)
            code = raw
            conf = float(q[0])
            source = "整窗"
            confirmed = False
            if pile and area <= 185:
                ch, x, y, s = pile[0]
                extra = decode(votes[i], 0.99) if i in votes else ""
                if conf > 0.90:
                    if extra == ch and (not code or code == ch):
                        code = ch
                        source = "中心校正"
                        confirmed = True
                    if len(pile) >= 2 and (ch in raw or any(z[0] in raw for z in pile[1:])):
                        code = "".join(sorted(set(raw + "".join(z[0] for z in pile))))
                        source = "分件合并"
                        confirmed = True
                elif extra == ch and s > 0.99 and gate[i] < 0.12 and (conf > 0.45 or area < 25):
                    code = ch
                    source = "中心校正"
                    confirmed = True
                    conf = float(votes[i][0])
            priority = bool(code and ((gate[i] < 0.5 and conf > 0.90) or confirmed))
            if best[i] > 0.5 and not priority:
                code = ""
            outputs.append((code, conf, source if code else ""))
        return outputs
