"""Serialize visual predictions and externally supplied lyric slots as v0.4 Gongche."""

import csv
import json
import re
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

Position = tuple[int, int, int]
_PITCH = re.compile(r"[合四一上尺工凡六五乙][+-]?|[仩伬仜]")
_MARKS = re.compile(r"[1-8/hscd]*")
_STYLES = {"D": "叠", "B": "腔=带", "H": "腔=滑"}


@dataclass(frozen=True)
class Lyric:
    text: str
    segment: str = ""
    lyric_type: str = ""


def read_lyrics(path: Path) -> dict[Position, Lyric]:
    """Read literal OCR text. Only a separate typed column can introduce a special host."""
    lyrics = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, strict=True)
        fields = reader.fieldnames or []
        if not {"page", "col", "row", "ocr"} <= set(fields) or len(set(fields)) != len(fields):
            raise ValueError("唱词表需要唯一的 page,col,row,ocr 列")
        for i, row in enumerate(reader, 2):
            try:
                p, c, r = (int(row[k]) for k in ("page", "col", "row"))
                if p < 1 or not 1 <= c <= 3 or not 1 <= r <= 19:
                    raise ValueError
            except (TypeError, ValueError) as exc:
                raise ValueError(f"唱词表第 {i} 行页栏格无效") from exc
            if (p, c, r) in lyrics:
                raise ValueError(f"唱词表第 {i} 行重复位置 {(p, c, r)}")
            if None in row or None in row.values():
                raise ValueError(f"唱词表第 {i} 行列数错误")
            text = row["ocr"]
            if "\r" in text or "\n" in text or "\x00" in text:
                raise ValueError(f"唱词表第 {i} 行含换行或空字符")
            lyrics[p, c, r] = Lyric(
                text if text.strip() else "", row.get("segment", ""), row.get("lyric_type", "")
            )
    return lyrics


def _literal(text):
    if not text.strip() or re.search(r"[\x00\r\n\ud800-\udfff]", text):
        raise ValueError("唱词必须是非空单行文字")
    if len(text) == 1 and text not in "[]{}<>〔〕「」【】〖〗@;_~+^|\\#＝=":
        return text
    return "「" + text.replace("\\", "\\\\").replace("」", "\\」") + "」"


def _marks(event):
    marks = event["marks"]
    if not _MARKS.fullmatch(marks):
        raise ValueError("无法识别音旁记号")
    style = event.get("style")

    # Only a contiguous, classified cluster can represent a single repeated technique.
    def point(match):
        dots = match[0]
        if len(dots) == marks.count("d"):
            if dots == "d":
                label = _STYLES.get(style)
                return f"[{label};据=推;原=d]" if label else "d"
            if style == "R" and dots in ("dd", "ddd") and not set(marks).intersection("/sc"):
                name = "三叠" if dots == "dd" else "四叠"
                return f"[{name};据=推;原={dots}]"
        return "[d]" * len(dots)

    return re.sub("d+", point, marks)


def _sounds(events):
    parts = []
    for small, run in groupby(events, key=lambda e: e.get("size") == "小"):
        if small:
            parts.append("(")
        for event in run:
            pitch = event["pitch"]
            if not _PITCH.fullmatch(pitch):
                raise ValueError("模型谱字不在工尺音表中")
            score = event.get("pitch_score")
            if score == "" or (score is not None and float(score) < 0.85):
                pitch = f"[疑={pitch}]"
            parts.append(pitch + ("[主=?]" if small else "") + _marks(event))
        if small:
            parts.append(")")
    return "".join(parts)


def _slot(cell, lyric):
    word = cell["word_marks"]
    if not re.fullmatch("[1-8]*", word):
        raise ValueError("无法识别字旁板眼")
    sounds = _sounds(cell["events"])
    if lyric.lyric_type == "无词":
        if lyric.text or not sounds or word:
            raise ValueError("无词格须有音，不能有唱词或独立字旁板眼")
        head = "_"
    elif lyric.lyric_type in ("", "唱词", "衬字"):
        if not lyric.text:
            if sounds or word or lyric.lyric_type or cell["kind"] != "未检出":
                return None
            return ""
        head = ("+" if lyric.lyric_type == "衬字" else "") + _literal(lyric.text)
    else:
        raise ValueError("lyric_type 只接受唱词、衬字或无词")
    return head + "".join(f"[{m}]" for m in word) + ("{" + sounds + "}" if sounds else "")


def document(pages, lyrics, *, cells=()):
    """Consume pages in reading order. Only an explicit segment change breaks a line."""
    wanted = set(cells)
    seen = set()
    missing = []
    lines, line = [], []
    segment = ""
    for page in pages:
        for cell in sorted(page, key=lambda c: (int(c["col"]), int(c["row"]))):
            pos = tuple(int(cell[k]) for k in ("page", "col", "row"))
            if wanted and pos not in wanted:
                continue
            if pos in seen:
                raise ValueError(f"重复位置 {pos}")
            seen.add(pos)
            lyric = lyrics.get(pos, "")
            if isinstance(lyric, str):
                lyric = Lyric(lyric)
            try:
                slot = _slot(cell, lyric)
            except ValueError as exc:
                raise ValueError(f"页栏格 {pos} {exc}") from exc
            if slot is None:
                missing.append(".".join(map(str, pos)))
                continue
            if not slot:
                continue
            if lyric.segment and lyric.segment != segment:
                if line:
                    lines.append("".join(line))
                    line = []
                segment = lyric.segment
            line.append(slot)
    if wanted - seen:
        raise ValueError(f"未检出所选字位 {sorted(wanted - seen)}")
    if missing:
        raise ValueError(f"缺唱词，请补录字位或确认无词音。页栏格 {'、'.join(missing)}")
    if line:
        lines.append("".join(line))
    if not lines:
        raise ValueError("未找到可写入的字位，无法生成空正文")
    return {"schemaVersion": "0.4", "gongche": lines}


def write_document(doc, path=None, *, overwrite=False):
    data = json.dumps(doc, ensure_ascii=False, indent=2) + "\n"
    if path is None:
        print(data, end="")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "notation.json"
        staged.write_text(data, encoding="utf-8")
        if overwrite:
            staged.replace(path)
        else:
            path.hardlink_to(staged)
