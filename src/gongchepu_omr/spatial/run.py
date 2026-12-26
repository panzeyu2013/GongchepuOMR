import json

import cv2
import numpy as np

from ..column.links import Linker
from ..column.run import Reader as Column
from ..layout import key
from ..refine.run import entry
from ..study.run import categorize
from ..study.style import NAMES, TYPES
from ..wide.net import Joint
from ..wide.reader import pure
from ..wide.symbols import BITS, pack, unpack
from . import standalone
from .base import narrow, straight
from .decoder import decode, prepare
from .features import evidence
from .io import ROOT, cut, matrix
from .step import Step


def settings():
    return json.loads((ROOT / "final.json").read_text(encoding="utf-8"))


class Reader:
    def __init__(self, config=None):
        self.config = settings() if config is None else config
        self.origin = Column()
        self.linker = Linker()
        self.style = self.origin.style
        self.word_detector = self.origin.words.chip
        self.prior = self.origin.model.stack.prior
        self.lane = Joint.load(ROOT / "lane.npz")
        self.step = Step.load()

    def classify(self, k, mat, nodes, i, marks, e):
        if not any(c in marks for c in "cd"):
            return
        x, y = nodes[i].x, nodes[i].y
        img = cv2.resize(
            cut(k, mat, x - 43, y - 40, 88, 112), (56, 72), interpolation=cv2.INTER_AREA
        )
        near = np.array(
            [[y - nodes[i - 1].y if i else 110, nodes[i + 1].y - y if i + 1 < len(nodes) else 110]]
        )
        q = self.style.predict(img[None], near)[0]
        tag, safe, reason = categorize(marks, q, len(nodes) - i - 1, img)
        e.update(pattern=tag, style=safe, style_name=NAMES[safe], style_reason=reason)
        if safe in TYPES:
            e["names"] = e["names"].replace("下点（叠、带或滑待辨）", NAMES[safe])
        if tag in TYPES:
            e.update(style_score=round(float(q.max()), 4))
            e.update({f"prob_{t}": round(float(s), 5) for t, s in zip(TYPES, q)})

    def revise(self, r, base, data):
        k = key(r)
        mat = matrix(r)
        prep = prepare(k, r, mat, base, data, **self.config)
        nodes, why, sep, seq = prep
        notes, scores = decode(self.prior, r, prep, **self.config)
        old = unpack(r["code"])
        if sep:
            n, x, y, w, h = sep
            xy = mat @ np.array([(x + w) / 2, (y + h) / 2, 1])
            r.update(
                insert_x=round(xy[0]),
                insert_y=round(xy[1]),
                after_insert=pack(old[n + 1 :]),
                insert_reading="口旁小字，后段单列待核",
            )
        if notes != old and not why:
            if [a for a, b in old] != [a for a, b in notes]:
                why.append("谱字复判")
            if [b for a, b in old] != [b for a, b in notes]:
                why.append("记号复判")
        observed = []
        for j, (t, (p, m), n, s) in enumerate(zip(nodes, scores, notes, seq)):
            same = len(old) == len(notes) and t.index == j and n[1] == old[j][1]
            event = entry(p, m, n)
            if same:
                previous = r["events"][j]
                for field in (
                    "pattern",
                    "style",
                    "style_name",
                    "style_score",
                    "style_reason",
                    "prob_D",
                    "prob_B",
                    "prob_H",
                    "names",
                ):
                    if previous.get(field) not in (None, ""):
                        event[field] = previous[field]
            else:
                self.classify(k, mat, nodes, j, n[1], event)
            x, y = mat @ np.array([t.x, t.y, 1])
            event.update(
                small_score=round(float(s[2]), 5),
                air_score=round(float(m[BITS.index(("/", 1))]), 5),
                point_score=round(float(m[BITS.index(("d", 1))]), 5),
                host_x=round(x),
                host_y=round(y),
                strip_x=t.x,
                strip_y=t.y,
                peaks=t.votes,
                more=round(t.more, 5),
                gap=round(t.gap, 1),
                origin="新定位" if t.index < 0 else "原谱位",
            )
            observed.append(event)
        flags = [
            s
            for s in r["review"].split("、")
            if s and s not in ("谱字待核", "记号待核", "腔法待辨")
        ]
        if any(t["pitch_score"] < 0.85 for t in observed):
            flags.append("谱字待核")
        if any(t["mark_score"] < 0.70 for t in observed):
            flags.append("记号待核")
        if any(t.get("style") == "?" for t in observed):
            flags.append("腔法待辨")
        if nodes and nodes[-1].more > 0.68 and not sep and "插字" not in r["review"]:
            flags.append("尾部待核")
        r.update(
            code=pack(notes),
            visual=pack(pure(scores, self.config.get("thr", 0.35))),
            events=observed,
            revision="、".join(why),
            review="、".join(dict.fromkeys(flags + why)),
        )

    def finish(self, records, base, views):
        for r in records:
            if r["kind"] == "音旁":
                k = key(r)
                self.revise(r, base[k], views[k])
        standalone.apply(records, self.word_detector)
        self.linker.apply(records)
        return records

    def page(self, p):
        records = list(self.origin.run(p))
        ks = [(key(r), matrix(r)) for r in records if r["kind"] == "音旁"]
        raw = straight(self.origin.model, ks)
        narrow_data = narrow(self.origin.model, ks)
        data = evidence(ks, self.lane, self.step, raw, narrow_data)
        return self.finish(records, raw, data)
