"""PDF-to-document recognition without a pre-existing text file."""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pymupdf

from gongchepu_omr import Recognizer
from gongchepu_omr.cli import main
from gongchepu_omr.ocr import TextReader, assemble, automatic, lattice, model_directory


class OCRTest(unittest.TestCase):
    def test_external_model_directory(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.dict(os.environ, {"GONGCHEPU_OCR_MODEL_DIR": d}),
        ):
            path = Path(d)
            with self.assertRaisesRegex(FileNotFoundError, "inference.pdiparams.*--ocr"):
                model_directory()
            for name in ("inference.json", "inference.pdiparams", "inference.yml"):
                (path / name).touch()
            self.assertEqual(model_directory(), path)
            with patch.object(Path, "home", return_value=path):
                os.environ.pop("GONGCHEPU_OCR_MODEL_DIR")
                with self.assertRaisesRegex(FileNotFoundError, "official_models"):
                    model_directory()

    def test_repeated_glyphs(self):
        model = TextReader.__new__(TextReader)
        tiles = [np.full((48, 48), 255, np.uint8)] * 7
        model.alphabet = ["", "甲", "乙"]
        scores = np.zeros((2, 36, 3))
        scores[:, 3::6, 1] = 0.99
        scores[1, 3, 2] = 1
        with patch.object(model, "_scores", return_value=scores):
            self.assertEqual(model.read(tiles), list("甲甲甲甲甲甲乙"))

    def test_dense_text_grid(self):
        img = np.full((400, 400), 255, np.uint8)
        for x in (100, 230):
            for y in (70, 131, 192, 253):
                img[y - 18 : y + 18, x - 20 : x + 20] = 0
        np.testing.assert_allclose(
            lattice(img, [100, 230], 30, 290, 61), [70, 131, 192, 253], atol=2
        )
        self.assertFalse(lattice(img, [320], 30, 290, 61))

    def test_structure(self):
        doc = assemble(
            [
                ("title", "甲"),
                ("heading", "乙丙"),
                ("aside", "甲調"),
                ("song", "丁{工}"),
                ("song", "戊{尺}"),
                ("speech", "旦甲"),
                ("speech", "乙貼丙"),
                ("cue", "合"),
                ("interjection", "丁"),
            ]
        )
        self.assertEqual(
            doc,
            {
                "schemaVersion": "0.4",
                "gongche": [
                    "#甲",
                    "【乙丙】（甲調）",
                    "丁{工}戊{尺}",
                    "＝[角=旦]甲乙",
                    "＝[角=貼]丙",
                    "[科介]合",
                    ">丁",
                ],
            },
        )

    def test_no_empty_body(self):
        with self.assertRaisesRegex(ValueError, "空正文"):
            automatic([], None)
        with self.assertRaisesRegex(ValueError, "未检出"):
            automatic([], None, [(1, 2, 3)])

    def test_pdf_command_without_lyrics(self):
        class Reader:
            def page(self, p):
                return [
                    dict(
                        page=p,
                        col=1,
                        row=1,
                        x=100,
                        y=100,
                        events=[dict(pitch="上", marks="2/")] if p == 1 else [],
                        word_marks="" if p == 1 else "3",
                    )
                ]

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "sample.pdf"
            with pymupdf.open() as pdf:
                for _ in range(2):
                    pdf.new_page(width=416, height=610)
                pdf.save(path)
            with (
                patch("gongchepu_omr.spatial.run.Reader", Reader),
                patch.object(TextReader, "__init__", return_value=None),
                patch.object(TextReader, "read", side_effect=[["甲"], ["乙"]]),
                redirect_stdout(io.StringIO()) as out,
            ):
                main([str(path)])
            self.assertEqual(
                json.loads(out.getvalue()), {"schemaVersion": "0.4", "gongche": ["甲{上2/}乙[3]"]}
            )

    def test_external_override_skips_model(self):
        with patch("gongchepu_omr.ocr.TextReader", side_effect=AssertionError):
            r = Recognizer()
            doc = r.recognize(np.full((2440, 1664), 255, np.uint8), lyrics={(1, 1, 1): "甲"})
            self.assertEqual(doc["gongche"], ["甲"])
