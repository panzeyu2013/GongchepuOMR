import cv2
import numpy as np

from ..layout import scan
from .tail import sites


def samples(p):
    items = list(sites(p))
    info = np.array([v[0] for v in items])
    lyrics = np.stack(
        [
            cv2.resize(
                scan(p)[y - 44 : y + 44, x - 44 : x + 44], (48, 48), interpolation=cv2.INTER_AREA
            )
            for _, _, _, x, y in info
        ]
    )
    return {
        "info": info,
        "lyrics": lyrics,
        "strips": np.stack([v[2] for v in items]),
        "transforms": np.stack([v[3] for v in items]),
    }, [v[1] for v in items]


def active(e, q):
    return e[0] >= 180 and e[2] >= 38 and q > 0.70
