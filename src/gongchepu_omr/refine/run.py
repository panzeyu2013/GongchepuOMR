from ..wide.symbols import BITS, NAMES, PITCHES


def lab(mark):
    return "、".join(
        "下点（叠、带或滑待辨）" if ch == "d" else "撮腔候选" if ch == "c" else NAMES[ch]
        for ch in mark
    )


def entry(score, m, label):
    n, marks = label
    return {
        "pitch": n,
        "marks": marks,
        "names": lab(marks),
        "pitch_score": round(float(score[1 + PITCHES.index(n)]), 4),
        "mark_score": round(
            float(min((v if marks.count(c) >= k else 1 - v) for (c, k), v in zip(BITS, m))), 4
        ),
    }
