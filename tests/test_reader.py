"""Self-contained inference tests. All page fixtures are created in memory."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pymupdf

from gongchepu_omr import Recognizer, read_lyrics
from gongchepu_omr.cli import main, parser, selection
from gongchepu_omr.layout import scan
from gongchepu_omr.source import HEIGHT, WIDTH, images, normalize


class InputTest(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.tmp = Path(d.name)

    def test_dimensions(self):
        self.assertEqual(normalize(np.zeros((1220, 832, 3), "uint8")).shape, (HEIGHT, WIDTH))
        for bad in (np.zeros((20, 20), "uint8"), np.zeros((2, 2)), np.zeros(2, "uint8")):
            with self.assertRaises(ValueError):
                normalize(bad)

    def test_pdf_render_and_page_range(self):
        path = self.tmp / "sample.pdf"
        with pymupdf.open() as pdf:
            for _ in range(2):
                pdf.new_page(width=416, height=610)
            pdf.save(path)
        self.assertEqual([n for n, _ in images(path, range(1, 3))], [1, 2])
        for numbers in ([0], [1, 3], [], range(2, 1)):
            with self.assertRaises(ValueError):
                list(images(path, numbers))

    def test_full_size_embedded_image(self):
        path = self.tmp / "original.pdf"
        canvas = np.full((HEIGHT, WIDTH), 255, np.uint8)
        canvas[400:470, 520:560] = 0
        with pymupdf.open() as doc:
            pg = doc.new_page(width=416, height=610)
            pg.insert_image(pg.rect, stream=cv2.imencode(".png", canvas)[1].tobytes())
            doc.save(path)
        _, result = next(images(path, [1]))
        np.testing.assert_array_equal(result, canvas)

    def test_bad_input(self):
        for suffix in ("png", "pdf"):
            file = self.tmp / ("bad." + suffix)
            file.write_bytes(b"")
            with self.assertRaises(ValueError):
                list(images(file, [1]))

    def test_cli_page_selection(self):
        cli = parser()

        def select(args):
            return selection(cli.parse_args([*args.split(), "--ocr", "text.csv"]))

        self.assertEqual(select("x.pdf --cell 2 3 19 --cell 2 1 2"), ([2], {(2, 3, 19), (2, 1, 2)}))
        self.assertEqual(select("x.pdf --page 3 --page 1")[0], [1, 3])
        for raw in (
            "x.pdf --range 3 2",
            "x.png --range 1 2",
            "x.pdf --cell 1 4 1",
            "x.jpg --page 0",
        ):
            with self.assertRaises(ValueError):
                select(raw)

    def test_ocr_input(self):
        path = self.tmp / "text.csv"
        path.write_text(
            "page,col,row,ocr,segment,lyric_type\n1,1,1,呀,甲,衬字\n", encoding="utf-8-sig"
        )
        self.assertEqual(read_lyrics(path)[1, 1, 1].lyric_type, "衬字")
        for bad in ["1,1,1,X,,", "1,6,1,X,,", "1,1,2,字"]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                path.write_text(
                    "page,col,row,ocr,segment,lyric_type\n1,1,1,X,,\n" + bad, encoding="utf-8"
                )
                read_lyrics(path)


class InferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reader = Recognizer()
        cls.blank = np.full((HEIGHT, WIDTH), 255, np.uint8)

    def test_empty_image_and_context_cleanup(self):
        with self.assertRaisesRegex(ValueError, "空正文"):
            self.reader.recognize(self.blank, 4, lyrics={})
        with self.assertRaises(LookupError):
            scan(4)
        doc = self.reader.recognize(self.blank, 4, lyrics={(4, 1, 2): "乙", (4, 1, 1): "甲"})
        self.assertEqual(doc, {"schemaVersion": "0.4", "gongche": ["甲乙"]})

    def test_cli_only_one_document(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("gongchepu_omr.cli.Recognizer", return_value=self.reader),
        ):
            image = Path(tmp) / "竖页.png"
            image.write_bytes(cv2.imencode(".png", self.blank)[1].tobytes())
            extra = Path(tmp) / "external.csv"
            extra.write_text("page,col,row,ocr\n2,1,1,甲\n2,1,2,乙\n", encoding="utf-8")
            dest = Path(tmp) / "out" / "notation.json"
            base = [str(image), "--ocr", str(extra)]
            args = [*base, "--page", "2", "-o", str(dest)]
            main(args)
            self.assertEqual(list(dest.parent.iterdir()), [dest])
            self.assertEqual(
                json.loads(dest.read_text(encoding="utf-8")),
                {"schemaVersion": "0.4", "gongche": ["甲乙"]},
            )
            with redirect_stdout(io.StringIO()) as output:
                main([*base, "--cell", "2", "1", "2"])
            self.assertEqual(
                json.loads(output.getvalue()), {"schemaVersion": "0.4", "gongche": ["乙"]}
            )
            for invalid in (
                args,
                [*base, "--cell", "2", "1", "19"],
                [*base, "--page", "2", "--force", "-o", str(extra)],
            ):
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as err:
                    main(invalid)
                self.assertEqual(err.exception.code, 2)
            before = dest.read_bytes()
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main([*base, "--page", "3", "--force", "-o", str(dest)])
            self.assertEqual(dest.read_bytes(), before)
