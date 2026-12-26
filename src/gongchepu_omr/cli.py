"""Command-line interface to the local reader."""

import argparse
import csv
import os
from pathlib import Path

from . import Recognizer, __version__
from .notation import read_lyrics, write_document


def parser():
    cli = argparse.ArgumentParser(
        prog="gongchepu-omr",
        description="离线识别竖排工尺谱，自动识别唱词，输出一份 v0.4 工尺正文 JSON。默认读取整个文件。",
    )
    cli.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    cli.add_argument("input", type=Path, help="PDF、PNG 或 JPEG 文件路径")
    scope = cli.add_mutually_exclusive_group()
    scope.add_argument("--page", type=int, action="append", help="PDF 页码或图片原页码，可重复指定")
    scope.add_argument(
        "--cell",
        type=int,
        action="append",
        nargs=3,
        metavar=("PAGE", "COL", "ROW"),
        help="PDF 页、右起栏、上起格，可重复指定。序号从 1 开始",
    )
    scope.add_argument(
        "--range", type=int, nargs=2, metavar=("FIRST", "LAST"), help="PDF 连续页，含首尾"
    )
    cli.add_argument(
        "--ocr", type=Path, help="可选，指定人工唱词表替代自动 OCR，含 page,col,row,ocr 列"
    )
    cli.add_argument("-o", "--output", type=Path, help="正文 JSON 文件路径，默认写入标准输出")
    cli.add_argument("--force", action="store_true", help="允许覆盖指定的正文文件")
    return cli


def selection(args):
    wanted = set(map(tuple, args.cell or []))
    if args.cell:
        if any(c not in (1, 2, 3) or not 1 <= r <= 19 for p, c, r in wanted):
            raise ValueError("栏为 1 至 3，格为 1 至 19，第 19 格只在检测到栏尾时可用")
        numbers = sorted({p for p, c, r in wanted})
    elif args.page:
        numbers = sorted(set(args.page))
    elif not args.range:
        return None, wanted
    else:
        if args.input.suffix.lower() != ".pdf":
            raise ValueError("--range 只适用于 PDF")
        first, last = args.range
        if not 1 <= first <= last:
            raise ValueError("请输入有效的起止页码")
        numbers = range(first, last + 1)
    if not isinstance(numbers, range) and min(numbers) < 1:
        raise ValueError("页码从 1 开始")
    if args.input.suffix.lower() != ".pdf" and len(numbers) > 1:
        raise ValueError("一张图片只能指定一个原页码")
    return numbers, wanted


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    if not args.input.is_file():
        cli.error(f"找不到输入文件 {args.input}")
    if args.force and not args.output:
        cli.error("--force 需和 --output 一起使用")
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    try:
        numbers, wanted = selection(args)
        if args.output:
            if args.output.resolve() in {p.resolve() for p in (args.input, args.ocr) if p}:
                raise ValueError("请将输出与输入文件分开保存")
            if args.output.suffix.lower() != ".json" or args.output.is_dir():
                raise ValueError("请指定 .json 文件路径")
            if args.output.exists() and not args.force:
                raise ValueError("目标文件已存在，请更换文件名或使用 --force")
        lyrics = read_lyrics(args.ocr) if args.ocr else None
        doc = Recognizer().pages(args.input, numbers, lyrics=lyrics, cells=wanted)
        write_document(doc, args.output, overwrite=args.force)
    except (ValueError, OSError, csv.Error) as e:
        cli.error(str(e))
