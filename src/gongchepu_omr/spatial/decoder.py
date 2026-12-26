from dataclasses import dataclass

import numpy as np

from ..wide.symbols import BITS, unpack
from .split import find


@dataclass
class Node:
    index: int
    x: int
    y: int
    votes: int
    peakp: np.ndarray
    peakm: np.ndarray
    pitch: np.ndarray
    nxt: np.ndarray
    more: float
    gap: float
    small: float
    marks: np.ndarray


def node(row):
    idx, x, y, t, (p, q, cont, gap, sm, m) = row
    n = sum(v[0] for v in t.values())
    if n:
        pp = sum(c * a for c, a, b in t.values()) / n
        mm = sum(c * b for c, a, b in t.values()) / n
    else:
        pp, mm = p, m
    return Node(idx, x, y, n, pp, mm, p, q, float(cont), float(gap), float(sm), m)


def plausible(u, v):
    dy = v.y - u.y
    return 15 <= dy <= 110 and abs(dy - u.gap) <= max(14, 0.50 * u.gap) and abs(u.x - v.x) <= 36


def support(u, v):
    if not plausible(u, v):
        return 0.0
    p = v.pitch.argmax()
    if v.peakp.argmax() != p or v.pitch[p] < 0.53 or v.peakp[p] < 0.44:
        return 0.0
    return float(0.38 * v.pitch[p] + 0.39 * v.peakp[p] + 0.23 * u.nxt[p])


def continuation(u, more=0.83, agreement=0.74, count=2, **kwargs):
    if len(u) < 2:
        return False
    h, t = u[-2:]
    return h.more >= more and t.votes >= count and support(h, t) >= agreement


def sequence(nodes, boundary=True, **cfg):
    """Test a gap only when both immediate neighbours support its direction."""
    original = [t for t in nodes if t.index >= 0]
    other = [t for t in nodes if t.index < 0]
    if not original or not boundary:
        return original, []
    ordered = []
    log = []
    for t in original:
        if ordered:
            last = ordered[-1]
            gap = t.y - last.y
            if gap >= 80 and last.more < 0.08 and t.votes < 5 and t.index == len(original) - 1:
                log.append("排除远端串行")
                break
            if gap > max(39, last.gap + 17):
                viable = [
                    j
                    for j in other
                    if last.y < j.y < t.y
                    and continuation([last, j], **cfg)
                    and plausible(j, t)
                    and j.more > 0.8
                    and j.nxt[t.pitch.argmax()] > 0.42
                ]
                if viable:
                    ordered.append(max(viable, key=lambda j: support(last, j)))
                    log.append("补中间音")
        ordered.append(t)
    if ordered and ordered[-1] is original[-1]:
        for _ in range(3):
            last = ordered[-1]
            ends = [t for t in other if continuation([last, t], **cfg)]
            if not ends:
                break
            ordered.append(max(ends, key=lambda t: support(last, t)))
            log.append("补尾音")
    return ordered, log


def choose(k, row, base, data, mat, **params):
    ys, _obs, _pred, _counts = base
    old = unpack(row["code"])
    nodes = [node(t) for t in data]
    sep = None
    if params.get("interjection", True):
        sep = next(find(k, mat, ys, row["code"]), None)
    if len(old) != len(ys) or sep or "插字" in row["review"]:
        n = sep[0] if sep else len(old)
        used = [t for t in nodes if 0 <= t.index < n]
        logs = ["小插字分组"] if sep else []
    else:
        used, logs = sequence(nodes, **params)
    return used, logs, sep


def blended(t, base, prev=None):
    if t.index < 0:
        p = 0.55 * t.pitch + 0.45 * t.peakp
        m = 0.55 * t.marks + 0.45 * t.peakm
        return p, m, t.small, p, m
    p, m, sm = base[t.index]
    q = 0.56 * t.pitch + 0.44 * t.peakp
    if prev is not None and prev.more > 0.7 and plausible(prev, t):
        q = 0.84 * q + 0.16 * prev.nxt
    mark = 0.58 * t.marks + 0.42 * t.peakm
    return p, m, sm, q, mark


def mix(seq, wp=0.3, wm=0.3, air=None, dot=None, side=None, **cfg):
    w = np.array(
        [
            air
            if c == "/" and air is not None
            else dot
            if c in "cd" and dot is not None
            else side
            if c in "67" and side is not None
            else wm
            for c, _ in BITS
        ],
        dtype="f",
    )
    return [(np.r_[0.0, p + wp * (q - p)], m + w * (z - m)) for p, m, s, q, z in seq]


def prepare(k, r, mat, base, data, **cfg):
    used, logs, sep = choose(k, r, base, data, mat, **cfg)
    seq = [blended(t, base[1], used[j - 1] if j else None) for j, t in enumerate(used)]
    return used, logs, sep, seq


def decode(
    prior,
    r,
    prepared,
    prior_weight=0.08,
    thr=0.35,
    agree=0.0,
    margin=0.1,
    retrace=0.0,
    repitch=0.0,
    adjacent=0.0,
    xcheck=0.0,
    **cfg,
):
    used, logs, _sep, seq = prepared
    mixed = mix(seq, **cfg)
    for j, (t, (p, m)) in enumerate(zip(used, mixed)):
        old, raw, _, q, z = seq[j]
        if t.index < 0:
            continue
        local = t.marks
        seen = t.peakm
        if agree and t.votes >= 3:
            yes = (seen >= 1 - margin) & (local >= 1 - margin) & (raw > 0.07)
            no = (seen < margin) & (local < margin) & (raw < 0.86)
            m = np.where(yes | no, m + agree * (z - m), m)
        if (
            repitch
            and t.votes >= 3
            and t.peakp.argmax() == t.pitch.argmax()
            and min(t.pitch.max(), t.peakp.max()) > 0.70
        ):
            p[1:] = p[1:] + repitch * (q - p[1:])
        if retrace and (logs or "插字处截断" in r["review"]):
            # The original host patch used a different gap or crossed an insert.
            m = raw + retrace * (z - raw)
            p[1:] = old + retrace * (q - old)
        # Resegmentation invalidates the old inter-note spacing features on the
        # preceding host. Re-examine spaced insertions if the old pitch was uncertain.
        changed = bool(logs) and (j + 1 == len(used) or used[j + 1].index < 0)
        doubtful = "插字处截断" in r["review"] and (old.max() < 0.65 or j == len(used) - 1)
        if adjacent and (changed or doubtful):
            m = raw + adjacent * (z - raw)
            p[1:] = old + adjacent * (q - old)
        # A corner next to a triangle sometimes lands on the following note.
        if (
            xcheck
            and t.votes >= 4
            and j > 0
            and "7" in unpack(r["code"])[min(j - 1, len(unpack(r["code"])) - 1)][1]
        ):
            idx = BITS.index(("6", 1))
            if max(local[idx], seen[idx]) < 0.12 and m[idx] < 0.73:
                m[idx] += xcheck * (z[idx] - m[idx])
        mixed[j] = (p, m)
    events = prior.read(mixed, prior_weight, thr)
    return events, mixed
