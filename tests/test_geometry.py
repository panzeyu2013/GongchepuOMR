"""Synthetic peaks and marker layouts. No score samples."""

import unittest

import numpy as np

from gongchepu_omr.layout import key
from gongchepu_omr.spatial.decoder import Node, sequence
from gongchepu_omr.spatial.standalone import select


class Geometry(unittest.TestCase):
    def test_doublet(self):
        def sample(index, x, y, more, count):
            a = np.array([0.0, 1.0])
            m = np.zeros(1)
            return Node(index, x, y, count, a, m, a, a, more, 30, 0.0, m)

        head = sample(0, 45, 20, 0.97, 7)
        nxt = sample(-1, 49, 50, 0.99, 4)
        tail = sample(-1, 49, 80, 0.02, 5)
        false = sample(-1, 130, 50, 0.99, 8)
        oldfar = sample(1, 55, 170, 1.0, 2)
        good, why = sequence([head, false, nxt, tail], count=3)
        self.assertEqual([u.y for u in good], [20, 50, 80])
        self.assertEqual(why, ["补尾音", "补尾音"])
        nxt.votes = 2
        self.assertEqual(len(sequence([head, false, nxt, tail], count=3)[0]), 1)
        self.assertEqual(sequence([tail, oldfar])[1], [])
        head.more = 0.01
        self.assertEqual(sequence([head, oldfar])[1], ["排除远端串行"])

    def test_compact_rows(self):
        c = {
            (1, 1, i): {
                "kind": "字旁" if i == 3 else "未检出",
                "x": 50,
                "y": i * 90,
                "word_marks": "1" if i == 3 else "",
                "word_score": 0.8,
                "gate": 0.0,
            }
            for i in range(1, 4)
        }
        parts = {(1, 1): {(98, 136, "3"): 0.99, (98, 194, "2"): 0.99, (98, 249, "1"): 0.99}}
        news = {key(t): t["marks"] for t in select(c, parts)}
        self.assertEqual(news, {(1, 1, 1): "3", (1, 1, 2): "2"})
        c[1, 1, 2]["kind"] = "音旁"
        self.assertFalse(select(c, parts))
