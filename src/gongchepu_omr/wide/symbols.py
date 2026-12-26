import re

PITCH = re.compile(r"[合四一上尺工凡六五乙][+-]?")

PITCHES = tuple("合四一上尺工凡六五乙") + (
    "工-",
    "上+",
    "尺+",
    "尺-",
    "上-",
    "凡-",
    "工+",
    "四-",
    "合-",
    "六+",
    "一-",
    "凡+",
)


MARKS = "12345678/hscd"


BITS = (
    tuple((k, 1) for k in MARKS)
    + tuple((k, 2) for k in "123567/d")
    + tuple((k, 3) for k in "1357d")
)


NAMES = dict(
    zip(
        "12345678/hscdp",
        (
            "头板",
            "小眼",
            "中眼",
            "头赠板",
            "底板",
            "侧小眼",
            "侧中眼",
            "腰赠板",
            "气口",
            "豁腔",
            "擞腔",
            "撮腔点",
            "叠带滑点",
            "点",
        ),
    )
)


def canon(text):
    return "".join(sorted(text, key=lambda k: (MARKS + "p").index(k)))


EVENT = re.compile(f"({PITCH.pattern})([{MARKS}]*)")


def unpack(code):
    """Consume the entire group or reject it. Never silently drop unknown symbols."""
    code = re.sub(r"[（()）\s]", "", code.lower())
    result = []
    i = 0
    while i < len(code):
        m = EVENT.match(code, i)
        if not m or m[1] not in PITCHES:
            return ()
        result.append((m[1], canon(m[2])))
        i = m.end()
    return tuple(result)


def pack(items):
    return "".join(n + m for n, m in items)
