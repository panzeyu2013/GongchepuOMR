import cv2
import numpy as np

from ..layout import scan
from ..refine.reading import reframe
from ..wide.detect import features
from .start import region

SHIFTS = np.array(
    [(0, 0), (0, -22), (0, 22), (0, 38), (-18, 28), (18, 18), (18, -20), (34, 14)], dtype="i"
)


Y, X = np.mgrid[:16, :16].astype("f") * 10 - 75


AX = np.array([0.54, -np.sqrt(1 - 0.54**2)])


AL = np.array([-AX[1], AX[0]])


CENTRE = np.array([48, 38, 1])


def image(im, m):
    return cv2.warpAffine(
        im, m, (96, 392), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=255
    )


def path(choices, info):
    # Each state carries a proposed physical note origin or an empty position.
    scores = []
    trail = []
    for j, states in enumerate(choices):
        paths = []
        for pos, cost, *_ in states:
            if j == 0:
                paths.append((cost, []))
                continue
            options = []
            for i, (prev, *_) in enumerate(choices[j - 1]):
                penalty = 0
                if pos is not None and prev is not None:
                    space = -(pos - prev) @ AX
                    # Adjacent lyrics must not be assigned the same diagonal segment.
                    expected = (info[j - 1, 3:5] - info[j, 3:5]) @ AX
                    penalty = min(1.25, ((space - expected) / 42) ** 2)
                    if space < 34:
                        penalty += 10
                options.append((scores[i] - penalty, trail[i] + [i]))
            val, steps = max(options, key=lambda t: t[0])
            paths.append((cost + val, steps))
        scores, trail = zip(*paths)
    k = int(np.argmax(scores))
    return trail[k] + [k]


def arrange(p, data, gate, locator):
    strips, mats, g, initial = reframe(p, data, gate)
    info = data["info"]
    coords = info[:, 3:5]
    im = scan(p)
    patches = np.stack(
        [region(im, int(x + dx), int(y + dy)) for x, y in coords for dx, dy in SHIFTS]
    )
    heat, conf = locator.predict(patches)
    uv = (
        np.column_stack([(heat * X).sum((1, 2)), (heat * Y).sum((1, 2))]).reshape(len(info), -1, 2)
        + SHIFTS
        + [92, -14]
    )
    conf = conf.reshape(len(info), -1)
    old = mats @ CENTRE
    candidates = []
    for i, (x, y) in enumerate(coords):
        opts = []
        for j in np.argsort(-conf[i]):
            pts = uv[i]
            q = conf[i]
            u, v = pts[j]
            if q[j] < 0.36 or u < 43 or u > 152 or v < -55 or v > 46:
                continue
            w = np.exp(-np.sum((pts - pts[j]) ** 2, 1) / 240.0) * q
            if w.sum() < 1.30:
                continue
            pos = (pts * w[:, None]).sum(0) / w.sum() + [x, y]
            if any(np.linalg.norm(pos - z) < 14 for z in opts):
                continue
            opts.append(pos)
            m = mats[i].copy()
            m[:, 2] += pos - old[i]
            candidates.append((i, pos, m, image(im, m), float(q[j]), float(w.sum())))
    qs = []
    if candidates:
        qs = gate.probabilities(
            features(
                {
                    "lyrics": data["lyrics"][[x[0] for x in candidates]],
                    "strips": np.stack([x[3] for x in candidates]),
                }
            )
        )
    choices = []
    for i, q in enumerate(initial):
        pos = old[i]
        dx, dy = pos - coords[i]
        cost = 3.3 * float(q) - 1.1 - ((dy + 10) / 38) ** 2 - ((dx - 88) / 62) ** 2
        choices.append([(None, 0.0, None, None, 0.0, 0.0, "空位")])
        if q > 0.5:
            choices[-1].append((pos, cost, mats[i], strips[i], q, 0.0, "保留"))
    for (i, pos, m, strip, peak, support), q in zip(candidates, qs):
        dx, dy = pos - coords[i]
        near = abs((pos - old[i]) @ AX) < 14 and abs((pos - old[i]) @ AL) < 70
        strong = peak > 0.82 and support > 1.9
        if initial[i] <= 0.5 and (not strong or (q < 0.45 and not (support > 3 and g[i] > 0.08))):
            continue
        if q < 0.19 and not strong:
            continue
        if initial[i] <= 0.5 and not (q > 0.65 or g[i] > 0.07):
            continue
        cost = (
            1.55 * float(q)
            + 1.35 * peak
            + 0.33 * min(5.0, support)
            - 1.25
            - ((dy + 10) / 60) ** 2
            - ((dx - 88) / 75) ** 2
        )
        if initial[i] > 0.5 and near:
            # The old strip is already centred. Retain it to avoid changing its other details.
            a = choices[i][1]
            choices[i][1] = (pos, max(a[1], cost + 0.2), *a[2:5], peak, "保留")
            continue
        choices[i].append((pos, cost, m, strip, max(0.51, float(q), peak), peak, "整栏重定位"))
    indices = np.zeros(len(info), int)
    for col in (1, 2, 3):
        js = np.flatnonzero(info[:, 1] == col)
        indices[js] = path([choices[i] for i in js], info[js])
    chosen = initial.copy()
    activity = []
    for i, j in enumerate(indices):
        pos, _, m, strip, q, loc, why = choices[i][j]
        if j == 0:
            if initial[i] > 0.5:
                chosen[i] = 0.02
                why = "整栏排重"
        else:
            chosen[i] = q
            strips[i] = strip
            mats[i] = m
        activity.append(
            (
                why,
                round(float(initial[i]), 5),
                round(float(loc), 5),
                round(float((mats[i] @ CENTRE - old[i]) @ AX), 2),
            )
        )
    return strips, mats, g, chosen, activity
