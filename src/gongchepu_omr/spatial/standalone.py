from collections import defaultdict

import cv2

from ..layout import key
from ..refine.chips import interpret
from ..refine.run import lab
from ..refine.words import word_crop


def components(c, net):
    """Scan neighbouring windows and deduplicate a mark seen in two successive crops."""
    pos = []
    chips = []
    for k, r in c.items():
        if r["kind"] == "音旁" or float(r["gate"]) > 0.12 or float(r["word_score"]) < 0.18:
            continue
        x, y = int(r["x"]), int(r["y"])
        for shift in (-50, -25, 0, 25, 50, 75):
            pos.append((k, x, y + shift))
            chips.append(word_crop(k[0], x, y + shift))
    heads = defaultdict(dict)
    if not chips:
        return heads
    for (k, x, y), boxes in zip(pos, interpret(chips, net)):
        for m, u, v, p in boxes:
            if p < 0.985 or m not in "123467":
                continue
            a, b = x + 19 + u, y + v - 52
            if not 33 <= a - x <= 60:
                continue
            col = heads[k[:2]]
            if (a, b, m) in col:
                continue
            col[(a, b, m)] = float(p)
    # Long bottom strokes may touch an adjacent lyric. Keep low-contrast horizontal ink.
    for (position, x, y), im in zip(pos, chips):
        mask = ((im > 96) & (im < 232)).astype("uint8")
        for u, v, w, h, size in cv2.connectedComponentsWithStats(mask, 8)[2][1:]:
            if 40 <= w <= 88 and 3 <= h <= 17 and w >= 4 * h and size >= w * 2 and 0 < v < 111 - h:
                heads[position[:2]][(int(x + 19 + u + w // 2), int(y + v + h // 2 - 52), "5")] = 1.0
    return heads


def select(c, boxes):
    # Place existing word marks before assigning other rows. Never move an existing pitch.
    anchors = {}
    candidates = []
    for k, r in c.items():
        if r["kind"] == "音旁" or float(r["gate"]) > 0.12 or float(r["word_score"]) < 0.18:
            continue
        x, y = int(r["x"]), int(r["y"])
        col = boxes[k[:2]]
        for (a, b, ch), prob in col.items():
            if ch not in "1234" or not 33 <= a - x <= 60 or abs(b - y) > 57:
                continue
            if r["word_marks"] and ch not in r["word_marks"]:
                continue
            side = [
                (j, z) for u, z, j in col if j in "67" and abs(u - a) < 15 and 12 <= z - b <= 43
            ]
            mark = ch + (side[0][0] if len(side) == 1 else "")
            if any(j == "5" and abs(a - u) < 32 and 16 <= z - b <= 50 for u, z, j in col):
                mark = ch + "5" + mark[1:]
            cost = abs(a - x - 45) + abs(b - y + 5)
            candidates.append((int(not r["word_marks"]), cost, k, a, b, mark, prob))

    def occupied(k, a, b):
        return any(
            key0[:2] == k[:2] and abs(u - a) < 15 and abs(v - b) < 13
            for key0, (u, v) in anchors.items()
        )

    result = []
    ordered = sorted(candidates)
    for missing, _, k, a, b, _, _ in ordered:
        if not missing and k not in anchors and not occupied(k, a, b):
            anchors[k] = (a, b)
    # With no anchor a nearby second row must not steal the first row's mark.
    nearest = {}
    for _, cost, k, *_ in ordered:
        nearest.setdefault(k, cost)
    for _ in range(3):
        extra = []
        for missing, cost, k, a, b, mark, p in ordered:
            if not missing or k in anchors or occupied(k, a, b):
                continue
            r = c[k]
            close = []
            for step in (-1, 1):
                nxt = (*k[:2], k[2] + step)
                if nxt not in anchors:
                    continue
                u, v = anchors[nxt]
                if abs(a - u) <= 14 and 40 <= (v - b) * step <= 104:
                    close.append(nxt)
            if not close and not (
                len(mark) >= 2 and cost == nearest[k] and float(r["word_score"]) > 0.9
            ):
                continue
            if float(r["word_score"]) < 0.35:
                continue
            why = "同栏相邻字旁记号" if close else "整窗与成对部件"
            extra.append((k, a, b, mark, p, why, close))
        if not extra:
            break
        for k, a, b, mark, p, why, close in extra:
            if k in anchors or occupied(k, a, b):
                continue
            anchors[k] = (a, b)
            result.append(
                {
                    "page": k[0],
                    "col": k[1],
                    "row": k[2],
                    "x": a,
                    "y": b,
                    "marks": mark,
                    "confidence": round(p, 5),
                    "method": why,
                    "neighbour": ",".join(".".join(map(str, t)) for t in close),
                    "score": c[k]["word_score"],
                }
            )
    return result


def detect(records, net):
    c = {key(r): r for r in records}
    return select(c, components(c, net))


def apply(records, net):
    c = {key(r): r for r in records}
    for note in detect(records, net):
        r = c[key(note)]
        m = note["marks"]
        flags = [s for s in r["review"].split("、") if s and s != "疑有独立板眼"]
        r.update(
            kind="字旁",
            word_marks=m,
            word_method=note["method"],
            word_names=lab(m),
            word_x=note["x"],
            word_y=note["y"],
            word_neighbour=note["neighbour"],
            word_component=note["confidence"],
            review="、".join(flags + ["字旁补检待核"]),
        )
