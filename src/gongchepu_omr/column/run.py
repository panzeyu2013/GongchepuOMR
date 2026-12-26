import json

import numpy as np

from ..layout import scan
from ..refine.independent import Beats
from ..refine.insert_read import Inserts
from ..refine.run import entry, lab
from ..study.lateral import find
from ..study.run import categorize, extend
from ..study.style import NAMES, TYPES, Style
from ..study.verifier import Validate, structure, windows
from ..wide.detect import Gate
from ..wide.reader import pure
from ..wide.symbols import BITS, pack
from .align import arrange, image
from .io import ROOT as BASE
from .policy import AUG, boundary, combine, view
from .start import Locator
from .votes import Model


class Reader:
    def __init__(self):
        self.model = Model()
        self.locator = Locator.load()
        self.style = Style.load()
        self.verify = Validate.load()
        self.config = json.loads((BASE / "config.json").read_text(encoding="utf-8"))
        policy = json.loads((BASE / "policy.json").read_text(encoding="utf-8"))
        self.n = policy.pop("views", 1)
        self.blend = policy.pop("blend", 0)
        self.config.update(policy)
        self.gate = Gate.load()
        self.words = Beats()
        self.inserts = Inserts(self.words.chip)

    def run(self, p):
        data = extend(p, self.gate)
        info = data["info"]
        strips, trans, g, gate, meta = arrange(p, data, self.gate, self.locator)
        word = self.words.read(p, info, g, gate)
        signals, base, patches = self.model.observe(scan(p), strips, trans)
        ids = [i for i in range(len(gate)) if gate[i] > 0.5 and not word[i][0]]
        if self.n > 1 and ids:
            im = scan(p)
            ms = [view(trans[i], a) for i in ids for a in AUG[1 : self.n]]
            others = self.model.observe(im, [image(im, m) for m in ms], ms)[0]
            for j, i in enumerate(ids):
                signals[i] = combine(
                    [signals[i], *others[j * (self.n - 1) : (j + 1) * (self.n - 1)]],
                    self.n,
                    self.blend,
                )
        crops = iter(t[0] for t in patches)
        styles = iter([])
        if patches:
            imgs, left, right = zip(*patches)
            styles = iter(self.style.predict(np.stack(imgs), np.column_stack((left, right))))
        ids = np.flatnonzero((gate > 0.5) & (info[:, 2] <= 18))
        cand = self.inserts.search([tuple(info[j, :3].tolist()) for j in ids]) if len(ids) else []
        extra = dict(zip(ids, cand))
        for i, (_, c, r, x, y) in enumerate(info.tolist()):
            seq, ts, _ = base[i]
            dist = [next(styles) for _ in seq]
            images = [next(crops) for _ in seq]
            events, scores = self.model.decode(signals[i], **self.config)
            visual = pure(scores, self.config["thr"])
            direct, prob, method = word[i]
            pitched = gate[i] > 0.5 and not direct
            typ = "音旁" if pitched else "字旁" if direct else "未检出"
            flags = []
            alignment, initial, confine, offset = meta[i]
            if alignment.startswith("整栏"):
                flags.append(alignment)
            raw_code = pack(events)
            notes = []
            inserts = []
            proposals = []
            lateral = []
            if r > 18:
                flags.append("栏尾补格")
            if pitched:
                for j, ((pp, m), item, q) in enumerate(zip(scores, events, dist)):
                    ev = entry(pp, m, item)
                    ev.update(
                        small_score=round(float(signals[i][j][-1]), 5),
                        air_score=round(float(m[BITS.index(("/", 1))]), 5),
                        point_score=round(float(m[BITS.index(("d", 1))]), 5),
                    )
                    tag, safe, reason = categorize(item[1], q, len(events) - j - 1, images[j])
                    if tag:
                        ev.update(
                            pattern=tag, style=safe, style_name=NAMES[safe], style_reason=reason
                        )
                        if safe in TYPES:
                            ev["names"] = ev["names"].replace("下点（叠、带或滑待辨）", NAMES[safe])
                        if tag in TYPES:
                            ev.update(style_score=round(float(q.max()), 4))
                            ev.update(
                                {f"prob_{t}": round(float(prob0), 5) for t, prob0 in zip(TYPES, q)}
                            )
                    notes.append(ev)
                if not events:
                    flags.append("空串")
                if len(set(map(len, ts))) != 1:
                    flags.append("音数分歧")
                if any(t["pitch_score"] < 0.85 for t in notes):
                    flags.append("谱字待核")
                if any(t["mark_score"] < 0.7 for t in notes):
                    flags.append("记号待核")
                if any(t.get("style") == "?" for t in notes):
                    flags.append("腔法待辨")
                for u, v, marks, pr, _ in sorted(extra.get(i, []), key=lambda t: t[1]):
                    xx, yy = data["transforms"][i] @ np.array([u - 32, v, 1])
                    xx, yy = round(xx), round(yy)
                    img = windows(p, xx, yy)
                    conf = float(self.verify.score([img])[0])
                    accept, why = structure(img, conf)
                    row = {
                        "x": xx,
                        "y": yy,
                        "marks": marks,
                        "names": lab(marks),
                        "score": round(pr, 4),
                        "verify": round(conf, 5),
                        "keep": int(accept),
                        "reason": why,
                    }
                    proposals.append(row)
                    if accept:
                        inserts.append(row)
                if inserts:
                    flags.append("插字复核")
                    cut = boundary(trans[i], seq, inserts)
                    if cut < len(events):
                        flags.append("插字处截断")
                        events = events[:cut]
                        notes = notes[:cut]
                        visual = visual[:cut]
                if r <= 18 and any("6" in m for pp, m in events):
                    lateral = list(find((p, c, r), self.verify))
                    if lateral:
                        flags.append("侧眼归属待核")
            if gate[i] != g[i]:
                flags.append("重定位")
            if typ == "字旁":
                flags.append("独立板眼待核")
            if 0.10 < gate[i] < 0.85:
                flags.append("有无谱待核")
            if not pitched and not direct and prob > 0.18:
                flags.append("疑有独立板眼")
            yield {
                "page": p,
                "col": c,
                "row": r,
                "act": "",
                "ocr": "",
                "alignment": alignment,
                "initial_gate": initial,
                "locator": confine,
                "cross_shift": offset,
                "x": x,
                "y": y,
                "kind": typ,
                "gate": round(float(gate[i]), 4),
                "before_gate": round(float(g[i]), 4),
                "word_score": round(float(prob), 4),
                "word_marks": direct,
                "word_method": method,
                "word_names": lab(direct),
                "code": pack(events) if pitched else "",
                "events": notes,
                "inserts": inserts,
                "proposals": proposals,
                "lateral": lateral,
                "review": "、".join(flags),
                "strip_candidate": raw_code,
                "visual": pack(visual),
                "matrix": ",".join(f"{v:.5f}" for v in trans[i].flatten()),
            }
