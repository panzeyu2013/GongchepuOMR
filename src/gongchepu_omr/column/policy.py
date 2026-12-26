import numpy as np

from ..wide.symbols import BITS

AUG = [(0, 0, 0), (-0.035, -4, 0), (0.035, 4, 0), (0.045, -3, -3), (-0.045, 3, 3)]


def view(m, aug):
    theta, u, v = aug
    return (
        np.vstack((m, [0.0, 0.0, 1.0]))
        @ np.array([[1, theta, u - 48 * theta], [0, 1, v], [0, 0, 1]])
    )[:2].astype("f")


def combine(items, n, w):
    main = items[0]
    other = [a for a in items[1:n] if len(a) == len(main)]
    if not other or not w:
        return main
    return [
        tuple((1 - w) * x + w * np.mean([s[j][i] for s in other], axis=0) for i, x in enumerate(a))
        for j, a in enumerate(main)
    ]


def change(
    q,
    mark,
    p,
    m,
    pt,
    mt,
    p2,
    m2,
    small,
    *,
    gas=0.0,
    dot=0.0,
    faint=0.0,
    small_note=0.0,
    special=0.0,
):
    if small_note and small > 0.5:
        q[1:] = (1 - small_note) * q[1:] + small_note * pt
    for i, (s, _) in enumerate(BITS):
        if special and s in "cd":
            mark[i] = (1 - special) * mark[i] + special * m[i]
        delta = gas if s == "/" else dot if s in "cd" else faint if s in "1345678" else 0
        if delta:
            mark[i] = np.clip(mark[i] - delta, 0, 1)
    return q, mark


def boundary(matrix, seq, inserts, tolerance=14):
    """A verified small lyric owns ink at and beyond its own centre."""
    stop = len(seq)
    for r in inserts:
        u, v = np.linalg.solve(
            matrix[:, :2], np.array([r["x"], r["y"]], dtype=float) - matrix[:, 2]
        )
        if not 0 <= u <= 96:
            continue
        for i, (y, *_) in enumerate(seq):
            if i > 0 and y >= v - tolerance:
                stop = min(stop, i)
                break
    return stop
