import cv2
import numpy as np

from ..layout import page
from ..wide.detect import features
from .style import TYPES
from .trail import active, samples


def position(g):
    # Separate small ink components. The beat is printed to the right of
    # its host (the note or its underdot). Conflicting pairs give no vote.
    spots = []
    for x, y, w, h, a in cv2.connectedComponentsWithStats((g < 129).astype("uint8"), 8)[2][1:]:
        if 3 <= w <= 9 and 3 <= h <= 9 and 9 <= a <= 48:
            spots.append((x + w // 2, y + h // 2))
    support = set()
    for x, y in spots:
        if 8 <= x <= 39 and 35 <= y <= 52:
            for u, v in spots:
                if 13 <= u - x <= 26:
                    if 10 <= y - v <= 26:
                        support.add("D")
                    if abs(y - v) <= 5:
                        support.add("H")
    return support.pop() if len(support) == 1 else ""


def categorize(m, q, last, g):
    if "c" in m and "d" not in m:
        return "C", "C", ""
    if "d" not in m:
        return "", "", ""
    if m.count("d") > 1:
        tip = (
            "气口或擞笔与多点共存"
            if "/" in m or "s" in m
            else ("三叠候选" if m.count("d") == 2 else "四叠候选")
        )
        return "R", "R", tip
    best = TYPES[int(q.argmax())]
    caution = ""
    loc = position(g) if m == "2d" and last and best in "DH" else ""
    if loc == "D" or (loc == "H" and last >= 2):
        return best, loc, ("实眼近谱字，下点在后" if loc == "D" else "实眼近下点，后有两音")
    if max(q) < 0.65:
        caution = "分类信心不足"
    elif len([c for c in m if c.isdigit()]) > 1:
        caution = "多板眼，核对三叠变例"
    elif best == "B" and "/" not in m:
        caution = "未读出气口"
    elif best != "B" and "/" in m:
        caution = "同音另有气口"
    elif best == "H" and last < 2:
        caution = "需核对后续两音"
    elif best in "HD" and not any(c.isdigit() for c in m):
        caution = "板眼不明"
    elif "c" in m:
        caution = "两类下点同时检出"
    elif last == 0:
        caution = "末音需看下一字"
    return best, "?" if caution else best, caution


def extend(p, gate):
    d = page(p)
    more, ink = samples(p)
    q = gate.probabilities(features(more))
    ids = [i for i, (e, v) in enumerate(zip(ink, q)) if active(e, v)]
    if not ids:
        return d
    return {k: np.concatenate([d[k], more[k][ids]]) for k in d}
