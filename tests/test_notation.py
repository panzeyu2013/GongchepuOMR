"""Synthetic slots for the v0.4 writer."""

import unittest

from gongchepu_omr import Lyric
from gongchepu_omr.notation import document


def slot(row=1, *, events=(), marks="", page=1):
    return dict(page=page, col=1, row=row, events=events, word_marks=marks, kind="未检出")


def note(pitch, marks="", **kw):
    return dict(pitch=pitch, marks=marks, **kw)


def single(text, *events, marks=""):
    doc = document([[slot(events=events, marks=marks)]], {(1, 1, 1): text})
    return doc["gongche"][0]


class InlineTest(unittest.TestCase):
    def test_word_beats_stay_separate(self):
        self.assertEqual(single("甲", marks="27"), "甲[2][7]")
        self.assertEqual(
            single("甲", note("四-", "2s3/"), note("六+", "hc"), marks="8"), "甲[8]{四-2s3/六+hc}"
        )
        self.assertEqual(single("乙", note("合", "12345678")), "乙{合12345678}")

    def test_style_is_inferred(self):
        for style, label in (("D", "叠"), ("B", "腔=带"), ("H", "腔=滑")):
            self.assertEqual(
                single("甲", note("尺", "/d", style=style)), "甲{尺/[" + label + ";据=推;原=d]}"
            )
        self.assertEqual(single("甲", note("工", "d", style="?")), "甲{工d}")
        self.assertEqual(single("甲", note("工", "dd", style="R")), "甲{工[三叠;据=推;原=dd]}")
        self.assertEqual(single("甲", note("工", "ddd", style="R")), "甲{工[四叠;据=推;原=ddd]}")
        self.assertEqual(single("甲", note("工", "/dd", style="R")), "甲{工/[d][d]}")
        self.assertEqual(single("甲", note("工", "d2d")), "甲{工[d]2[d]}")

    def test_uncertain_and_small(self):
        self.assertEqual(
            single(
                "甲",
                note("上+", "2", pitch_score=0.3),
                note("工", size="小"),
                note("尺", "/", size="小"),
                note("合"),
            ),
            "甲{[疑=上+]2(工[主=?]尺[主=?]/)合}",
        )

    def test_literal_text_and_host_type(self):
        self.assertEqual(single("[旦]甲{上}<1/4>"), "「[旦]甲{上}<1/4>」")
        self.assertEqual(single("」"), "「\\」」")
        self.assertEqual(single("_"), "「_」")
        self.assertEqual(single(Lyric("呀", lyric_type="衬字")), "+呀")
        self.assertEqual(single(Lyric("", lyric_type="无词"), note("工")), "_{工}")
        self.assertEqual(single("甲"), "甲")

    def test_no_invented_text_or_music(self):
        for text, events, marks in [
            ("", [note("合")], ""),
            ("", [], "2"),
            ("甲\n乙", [], ""),
            ("甲", [note("ABC")], ""),
            ("甲", [note("尺", "9")], ""),
            ("甲", [], "/"),
            (Lyric("", lyric_type="无词"), [], ""),
        ]:
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, "页栏格"):
                single(text, *events, marks=marks)

    def test_missing_hosts_reported_together(self):
        with self.assertRaisesRegex(ValueError, "1.1.1、1.1.2"):
            document([[slot(marks="1"), slot(2, events=[note("工")])]], {})

    def test_only_explicit_segments_break_lines(self):
        pages = [[slot(2), slot(1)], [slot(1, page=2), slot(2, page=2)]]
        lyrics = {
            (1, 1, 1): Lyric("甲", "a"),
            (1, 1, 2): "乙",
            (2, 1, 1): "丙",
            (2, 1, 2): Lyric("丁", "b"),
        }
        self.assertEqual(
            document(pages, lyrics), {"schemaVersion": "0.4", "gongche": ["甲乙丙", "丁"]}
        )
