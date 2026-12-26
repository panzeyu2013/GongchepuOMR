"""Read lyric slots and the narrow columns of dialogue directly from a normalized scan."""

import os
import re
from itertools import groupby
from pathlib import Path

import cv2
import numpy as np

from .notation import Lyric, _slot


def model_directory():
    """Find the locally installed recognizer without downloading any files."""
    override = os.environ.get("GONGCHEPU_OCR_MODEL_DIR")
    path = (
        Path(override).expanduser()
        if override
        else Path.home() / ".paddlex/official_models/PP-OCRv6_medium_rec"
    )
    files = ("inference.json", "inference.pdiparams", "inference.yml")
    missing = [name for name in files if not (path / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"唱词 OCR 模型目录 {path} 缺少 {'、'.join(missing)}。"
            "请将 GONGCHEPU_OCR_MODEL_DIR 指向 PP-OCRv6_medium_rec 目录，"
            "或使用 --ocr words.csv 提供唱词表。"
        )
    return path


class TextReader:
    def __init__(self):
        import paddle.inference as pi
        import yaml

        path = model_directory()
        config = yaml.safe_load((path / "inference.yml").read_text(encoding="utf-8"))
        self.alphabet = ["", *config["PostProcess"]["character_dict"], " "]
        cfg = pi.Config(str(path / "inference.json"), str(path / "inference.pdiparams"))
        cfg.disable_gpu()
        cfg.disable_glog_info()
        cfg.disable_mkldnn()
        cfg.set_cpu_math_library_num_threads(1)
        self.net = pi.create_predictor(cfg)
        self.ip = self.net.get_input_handle(self.net.get_input_names()[0])
        self.op = self.net.get_output_handle(self.net.get_output_names()[0])

    def _scores(self, strips):
        batch = np.asarray(strips, dtype="float32") / 127.5 - 1
        self.ip.copy_from_cpu(np.repeat(batch[:, None], 3, axis=1))
        self.net.run()
        scores = self.op.copy_to_cpu()
        if scores.shape[-1] != len(self.alphabet):
            raise ValueError("OCR 字表与模型不匹配")
        return scores

    def read(self, tiles):
        # Lay out the upright glyphs in reading order. Keep CTC peaks local to
        # each slot, including adjacent repetitions of the same character.
        if not tiles:
            return []
        width = 6
        pad = (-len(tiles)) % width
        batch = tiles + [np.full((48, 48), 255, np.uint8)] * pad
        strips = [np.hstack(batch[i : i + width]) for i in range(0, len(batch), width)]
        results = []
        for i in range(0, len(strips), 8):
            for scores in self._scores(strips[i : i + 8]):
                for group in np.split(scores, width):
                    best = group[:, 1:].max(axis=0)
                    idx = int(best.argmax())
                    results.append((self.alphabet[idx + 1], float(best[idx])))
        # An isolated crop gives a second reading if a neighbouring word
        # captured a CTC peak, or a small glyph was mistaken for punctuation.
        retries = [i for i, (s, q) in enumerate(results[: len(tiles)]) if q < 0.65 or not han(s)]
        for start in range(0, len(retries), 32):
            ids = retries[start : start + 32]
            for j, scores in zip(ids, self._scores([tiles[k] for k in ids])):
                best = scores[:, 1:].max(axis=0)
                for k in np.argsort(best)[-10:][::-1]:
                    s = self.alphabet[k + 1]
                    if han(s) and best[k] > 0.02:
                        if not han(results[j][0]) or best[k] > results[j][1]:
                            results[j] = (s, float(best[k]))
                        break
        return [s if han(s) and q > 0.01 else "□" for s, q in results[: len(tiles)]]


def han(s):
    return len(s) == 1 and ("㐀" <= s <= "鿿" or "𠀀" <= s <= "𲎯" or s in "〇々")


def tile(im, x, y, size):
    h = size // 2
    crop = im[y - h : y + h, x - h : x + h]
    return cv2.resize(crop, (48, 48), interpolation=cv2.INTER_AREA)


def ink(im, x, y, size):
    h = size // 2
    return np.count_nonzero(im[y - h : y + h, x - h : x + h] < 145)


def lattice(im, xs, top, end, step):
    """Fit a shared vertical pitch to a block by minimizing ink at the cuts."""
    masses = np.stack([(im[top:end, x - 40 : x + 40] < 145).sum(1) for x in xs])
    projection = masses.sum(0)
    strong = np.flatnonzero(np.convolve(projection, np.ones(13), "same") > 105 * len(xs))
    if not len(strong):
        return []
    first, last = strong[0], strong[-1]
    count = max(1, round((last - first + 12) / step))
    # Bound the search, including a partially cropped first or last glyph.
    base = (first + last - (count - 1) * step) / 2
    shifts, pitches = np.mgrid[-14:15, step - 2 : step + 2.1 : 0.25]
    centers = (base + shifts[..., None] + pitches[..., None] * np.arange(count)).round().astype(int)
    edges = (centers[..., :-1] + centers[..., 1:]) // 2
    smooth = np.convolve(projection, np.ones(5), "same")
    cost = (
        smooth[edges.clip(0, len(projection) - 1)].sum(-1)
        + 0.4 * shifts**2
        + 6 * (pitches - step) ** 2
    )
    return centers[np.unravel_index(cost.argmin(), cost.shape)] + top


def centered(im, x, y, size):
    h = size // 2
    _, xs = np.where(im[y - h : y + h, x - h - 9 : x + h + 9] < 145)
    if len(xs) < 62:
        return None
    xx = x + round(np.clip((xs.min() + xs.max()) / 2 - h - 9, -12, 12))
    return tile(im, xx, y, size)


def text_blocks(im, x, rows):
    top = rows[0]["y"] - 46
    end = rows[-1]["y"] + 46
    if rows[-1]["row"] == 18:
        end = max(end, 2090)
    right = [x + 255, x + 128]
    # Dialogue uses three columns in the horizontal space of one sung column.
    mass = [np.count_nonzero(im[top:end, u - 41 : u + 41] < 145) for u in right]
    if min(mass) > 520:
        ys = lattice(im, right, top, end, 61)
        if len(ys):
            chars = []
            for u in [*right, x]:
                for y in ys:
                    if u == x and y + 25 > end:
                        break
                    crop = centered(im, u, int(y), 62)
                    if crop is not None:
                        chars.append(crop)
                    elif u == x:
                        break
            if chars:
                yield "speech", chars
            top = int(ys[-1]) + 30
    elif (
        len(rows) == 18
        and mass[1] > 750
        and np.count_nonzero(im[top:end, x - 40 : x + 40] < 145) < 200
    ):
        yield (
            "title",
            [tile(im, right[1], int(y), 92) for y in lattice(im, [right[1]], top, end, 92)],
        )
        return
    # A switch back to full-size type may occur before the first sung word.
    if end - top < 55:
        return
    tail = []
    for row in rows:
        u, y = row["x"], row["y"]
        if y < top + 25 or ink(im, u, y, 88) < 100:
            continue
        patch = im[y - 45 : y + 45, u - 47 : u + 47] < 145
        yy, xx = np.where(patch)
        tail.append(
            (row, np.ptp(xx) >= 50 and np.ptp(yy) >= 52 and max(np.ptp(xx), np.ptp(yy)) >= 69)
        )
    # Small role cues and the title of a tune can share a column. Some
    # cues use three small glyphs in the height of two normal slots.
    full = [i for i, (_, span) in enumerate(tail) if span]
    start = full[0] if full else len(tail)
    stop = full[-1] + 1 if full else start
    if stop - start < 2:
        start = stop = len(tail)
    if start:
        prefix = tail[:start]
        u = int(np.median([r["x"] for r, _ in prefix]))
        ys = [r["y"] for r, _ in prefix]
        if start >= 2 and stop > start:
            dense = lattice(im, [u], ys[0] - 45, ys[-1] + 45, 61)
            if len(dense) > len(ys):
                ys = dense
                yield "cue", [tile(im, u + 10, int(y), 62) for y in ys]
            else:
                yield "cue", [tile(im, r["x"], r["y"], 92) for r, _ in prefix]
        else:
            yield "cue", [tile(im, r["x"], r["y"], 92) for r, _ in prefix]
    if stop > start:
        heading = tail[start:stop]
        yield "heading", [tile(im, r["x"], r["y"], 92) for r, _ in heading]
        # A short, tightly spaced annotation just right of a tune title.
        u = x + 70
        lo, hi = heading[0][0]["y"] - 45, heading[-1][0]["y"] + 45
        if np.count_nonzero(im[lo:hi, u - 23 : u + 24] < 145) > 400:
            ys = lattice(im, [u + 8], lo, hi, 54)
            if 2 <= len(ys) <= 5:
                yield "aside", [tile(im, u, int(y), 54) for y in ys]
    if stop < len(tail):
        yield "interjection", [tile(im, r["x"], r["y"], 92) for r, _ in tail[stop:]]


def blocks(im, rows, wanted):
    for _, col in groupby(rows, key=lambda r: r["col"]):
        column = list(col)
        x = int(np.median([r["x"] for r in column]))
        for music, group in groupby(column, key=lambda r: bool(r["events"] or r["word_marks"])):
            cells = list(group)
            if not music and not wanted:
                yield from text_blocks(im, x, cells)
                continue
            for cell in cells:
                pos = cell["page"], cell["col"], cell["row"]
                if wanted and pos not in wanted:
                    continue
                if music or ink(im, cell["x"], cell["y"], 88) > 100:
                    yield cell, [tile(im, cell["x"], cell["y"], 92)]


def fragments(im, rows, reader, wanted):
    parts = list(blocks(im, rows, wanted))
    chars = iter(reader.read([t for _, tiles in parts for t in tiles]))
    for kind, tiles in parts:
        text = "".join(next(chars) for _ in tiles)
        if not text:
            continue
        if isinstance(kind, dict):
            yield "song", _slot(kind, Lyric(text))
        else:
            if kind == "speech":
                text = "".join(
                    "〻" if ch == "□" and repetition(crop) else ch for ch, crop in zip(text, tiles)
                )
            yield kind, text


def repetition(crop):
    """Small vertical strokes in dialogue can be an iteration sign."""
    y, x = np.where(crop < 145)
    return 30 <= len(x) <= 110 and np.ptp(x) <= 9 and 12 <= np.ptp(y) <= 22


def dialogue(text):
    # Split common role cues in small print only. These boundaries still
    # need visual review since the same glyphs can occur in dialogue.
    if text.startswith("白"):
        yield "[科介]白"
        text = text[1:]
    for part in re.split(r"(?=[旦貼贴])", text):
        if not part:
            continue
        role = ""
        if part[0] in "旦貼贴":
            role, part = part[0], part[1:]
        if role and part.startswith("介"):
            yield "[科介]" + role + "介"
            part = part[1:]
            if not part:
                continue
        if not part or part in ("連", "连", "上", "下", "唱"):
            if role or part:
                yield "[科介]" + role + part
        else:
            yield "＝" + (f"[角={role}]" if role else "") + part


def assemble(parts):
    lines = []
    runs = [
        (kind, "".join(s for _, s in group))
        for kind, group in groupby(parts, key=lambda item: item[0])
    ]
    for i, (kind, text) in enumerate(runs):
        if kind == "song":
            lines.append(text)
        elif kind == "title":
            lines.append("#" + text)
        elif kind == "heading":
            lines.append("【" + text + "】")
        elif kind == "aside":
            if lines and lines[-1].endswith("】") and text.endswith(("調", "调")):
                lines[-1] += "（" + text + "）"
            else:
                lines.append(";" + text)
        elif kind == "speech":
            cue = ""
            if i + 1 < len(runs) and runs[i + 1][0] == "heading" and text[-1] in "唱合":
                cue = text[-1]
                text = text[:-1]
            lines.extend(dialogue(text))
            if cue:
                lines.append("[科介]" + cue)
        elif kind == "interjection":
            lines.append(">" + text)
        elif kind == "cue":
            if (
                text[0] in "旦貼贴生"
                and len(text) > 1
                and text[1:] not in ("上", "下", "唱", "上唱")
            ):
                lines.append(">[角=" + text[0] + "]" + text[1:])
            else:
                lines.append("[科介]" + text)
        else:
            raise ValueError("无法判定段类")
    if not lines:
        raise ValueError("未找到可写入的字位，无法生成空正文")
    return {"schemaVersion": "0.4", "gongche": lines}


def automatic(pages, reader, cells=()):
    wanted = set(cells)
    seen = set()
    parts = []
    for im, rows in pages:
        seen.update((r["page"], r["col"], r["row"]) for r in rows)
        parts.extend(fragments(im, rows, reader, wanted))
    if wanted - seen:
        raise ValueError(f"未检出所选字位 {sorted(wanted - seen)}")
    return assemble(parts)
