from pathlib import Path

import cv2
import numpy as np

BASE = Path(__file__).resolve().parent


W, H = 96, 392


def locate(page, im):
    # Projection peaks for each row of evenly spaced large characters. A restrained joint
    # fit stops text-only columns (three narrow lines per sung column) hijacking the grid.
    ink = (im < 140).astype("f")
    v = ink[328:2060].sum(axis=0)
    xmass = np.convolve(v, np.ones(78), "same") - 0.26 * np.convolve(v, np.ones(165), "same")
    lower, upper = (925, 1165) if page % 2 else (1085, 1390)
    x0, pitch = np.mgrid[lower:upper:2, 350:394:2]
    cols = x0[..., None] - np.arange(3) * pitch[..., None]
    prior = (pitch - 371) ** 2 * 5 + (x0 - (1055 if page % 2 else 1210)) ** 2 * 0.11
    score = xmass[cols].sum(-1) - prior
    c = cols[np.unravel_index(score.argmax(), score.shape)]
    mid = np.array([i + np.argmax(xmass[i - 18 : i + 19]) - 18 for i in c])
    # Find the top margin and spacing directly from horizontal ink valleys.
    t, step = np.mgrid[365:461:2, 88:96.6:0.25]
    bands = (t[..., None] + step[..., None] * np.arange(18)).round().astype(int)
    for j, x in enumerate(mid, 1):
        z = ink[:, x - 35 : x + 35].sum(axis=1)
        mass = np.cumsum(z)
        quality = (mass[bands + 29] - mass[bands - 29]) - 0.85 * (
            mass[bands + 53] - mass[bands + 38] + mass[bands - 38] - mass[bands - 53]
        )
        cost = quality.sum(-1) - 0.45 * (t - 414) ** 2 - 12 * (step - 92) ** 2
        ys = bands[np.unravel_index(cost.argmax(), cost.shape)]
        xs = []
        for y in ys:
            z = ink[y - 38 : y + 39, x - 53 : x + 54].sum(0)
            offset = np.clip((z @ (np.arange(107) - 53)) / (z.sum() + 1), -17, 17)
            xs.append(round(x + offset))
        for i, (xx, y) in enumerate(zip(xs, ys), 1):
            yield page, j, i, int(xx), int(y)


def rectify(im, x, y):
    # First pitch is typically about one lyric-width right and slightly above the lyric.
    sx, sy = x + 92, y - 14
    dy, dx = np.where(im[sy - 39 : sy + 40, sx - 35 : sx + 36] < 140)
    s = 0.54
    c = (1 - s * s) ** 0.5
    shift = np.median((dx - 35) * s - (dy - 39) * c) if len(dx) > 22 else 0.0
    shift = np.clip(shift, -33, 33)
    sx += s * shift
    sy -= c * shift
    mat = np.float32([[s, c, sx - s * 48 - c * 55], [-c, s, sy + c * 48 - s * 55]])
    strip = cv2.warpAffine(
        im, mat, (W, H), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR, borderValue=255
    )
    return strip, mat


def page_arrays(page, im):
    info = []
    lyrics = []
    strips = []
    transforms = []
    for p, j, i, x, y in locate(page, im):
        strip, mat = rectify(im, x, y)
        lyrics.append(
            cv2.resize(im[y - 44 : y + 44, x - 44 : x + 44], (48, 48), interpolation=cv2.INTER_AREA)
        )
        strips.append(strip)
        transforms.append(mat)
        info.append([p, j, i, x, y])
    return {
        "info": np.array(info, dtype="i"),
        "lyrics": np.stack(lyrics),
        "strips": np.stack(strips),
        "transforms": np.stack(transforms),
    }
