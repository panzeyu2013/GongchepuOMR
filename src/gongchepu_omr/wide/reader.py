from .symbols import BITS, PITCHES, canon


def pure(rows, threshold=0.5):
    return tuple(
        (PITCHES[p[1:].argmax()], canon(c for (c, n), z in zip(BITS, m) if z >= threshold))
        for p, m in rows
    )
