import json

from ..layout import key
from ..wide.symbols import pack, unpack
from .io import ROOT, ktxt


def following(k):
    return (*k[:2], k[2] + 1)


def candidate(left, right, small, other):
    if not left or not right:
        return "0", 0, 0.0
    e = left[-1]
    if (
        e["marks"].count("d") == 1
        and "/" in e["marks"]
        and e.get("pattern") == "B"
        and float(e.get("prob_B") or 0) >= 0.65
    ):
        return (
            "d",
            len(left),
            min(float(e["prob_B"]), float(e["air_score"]), float(e["point_score"])),
        )
    for n in range(1, min(4, len(left))):
        host = left[-n - 1]
        if "/" not in host["marks"]:
            continue
        # The first small note is the strongest cue. A compact final note may look larger.
        ss = [float(r["small_score"]) for r in left[-n:]]
        if ss[0] >= small and min(ss) >= other and not any(t["marks"] for t in left[-n:]):
            return str(n), len(left) - n, min(float(host["air_score"]), sum(ss) / n)
    return "0", 0, 0.0


class Linker:
    def __init__(self):
        self.cfg = json.loads((ROOT / "link_config.json").read_text(encoding="utf-8"))

    def apply(self, group):
        cells = {key(r): r for r in group}
        for k, r in cells.items():
            a = r["events"]
            b = cells.get(following(k), {}).get("events", [])
            link, i, score = candidate(a, b, self.cfg["small"], self.cfg["other"])
            why = ""
            if link == "d":
                why = "字末气口、单下点和带腔图形相合，下一格有谱"
            elif link != "0":
                why = "气口后有" + link + "个小谱字，直至字末，下一格有谱"
            elif (
                a and not b and candidate(a, [None], self.cfg["small"], self.cfg["other"])[0] != "0"
            ):
                why = "栏尾待核" if k[2] >= 18 else "下一格无音旁谱，暂不跨接"
            r.update(
                link=link,
                link_from=i or "",
                to=ktxt(following(k)) if i else "",
                next_pitch=b[0]["pitch"] if i else "",
                link_score=round(score, 5) if i else "",
                link_reason=why,
                before_link=r["code"],
            )
            flags = r["review"].split("、") if r["review"] else []
            for j, e in enumerate(a, 1):
                e["size"] = "小" if float(e["small_score"]) >= 0.5 else "常"
                e["style_before"] = e.get("style", "")
                m = e["marks"]
                if (
                    e.get("pattern") == "B"
                    and "/" in m
                    and m.count("d") == 1
                    and "c" not in m
                    and "s" not in m
                    and (
                        (j == len(a) and link == "d") or (j < len(a) and float(e["prob_B"]) >= 0.9)
                    )
                ):
                    e.update(
                        style="B",
                        style_name="带腔候选",
                        style_reason=why if j == len(a) else "同音有气口和单下点，后有本字续音",
                    )
                    e["names"] = e["names"].replace("下点（叠、带或滑待辨）", "带腔候选")
            if i and link != "d":
                for e in a[i:]:
                    e["size"] = "小"
                # Only break a visual/within-word prior tie. Do not generate an unseen pitch.
                visual = unpack(r["visual"])
                last = a[-1]
                freq = self.cfg["transitions"].get(r["next_pitch"], {})
                if len(visual) == len(a) and float(last["pitch_score"]) < 0.55:
                    p = visual[-1][0]
                    if (
                        p != last["pitch"]
                        and freq.get(p, 0) >= 4
                        and freq.get(p, 0) >= 3 * (1 + freq.get(last["pitch"], 0))
                    ):
                        last.update(pitch=p, pitch_score="")
                        r["code"] = pack([(u["pitch"], u["marks"]) for u in a])
                        r["link_reason"] += "，小音按视觉首选与跨字音序复核"
                        flags.append("跨字改读待核")
            if why and not i:
                flags.append("跨字待核")
            if "腔法待辨" in flags and all(e.get("style") != "?" for e in a):
                flags.remove("腔法待辨")
            r["review"] = "、".join(flags)
        return cells
