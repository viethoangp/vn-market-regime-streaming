import json
import tempfile
import unittest
from pathlib import Path

from labeling import adjudicate as adj


def rec(events, targets=(), **kw):
    return {"url_hash": kw.pop("h", "x"), "set": "gold", "overlap": False, "events": list(events),
            "targets": [{"target": t, "type": ty, "score": s} for t, ty, s in targets], "guideline_version": "v1.0", **kw}


class AdjudicateTest(unittest.TestCase):
    def test_diff(self):
        a = rec(["earnings", "dividend"], [("HPG", "ticker", 1)])
        self.assertEqual(adj.diff(a, rec(["dividend"], [("HPG", "ticker", 2)])), [])          # chung một loại, cùng lớp
        self.assertEqual(adj.diff(a, rec(["mna"], [("HPG", "ticker", 1)])), ["event"])
        self.assertEqual(adj.diff(a, rec(["earnings"], [])), ["targets"])
        self.assertEqual(adj.diff(a, rec(["earnings"], [("HPG", "ticker", 0)])), ["sentiment"])
        self.assertEqual(adj.diff(rec(["none"], [("MARKET", "market", 0)]), rec(["none"], [("none", "other", 0)])),
                         ["targets"])
        self.assertEqual(adj.diff(rec(["none"]), rec(["none"], [("None", "other", 0)])), [])

    def test_disputes_and_build(self):
        primary = {"a": rec(["earnings"], h="a"), "b": rec(["mna"], h="b"), "extra": rec(["mna"], h="extra")}
        second = {"a": rec(["earnings"], h="a"), "b": rec(["legal"], h="b")}
        hashes = ["a", "b"]
        todo = adj.disputes(primary, second, hashes)
        self.assertEqual(todo, {"b": ["event"]})
        with self.assertRaises(ValueError):
            adj.build_gold(primary, {}, hashes, todo)
        with tempfile.TemporaryDirectory() as d:
            r = adj.decision_record("b", primary["b"], ["legal"], [], "second", "hoang", todo["b"])
            adj.append_decision(r, Path(d))
            adj.append_decision({**r, "events": ["mna"], "decision": "primary"}, Path(d))
            decisions = adj.read_latest(Path(d) / "hoang.jsonl")
            self.assertEqual(len((Path(d) / "hoang.jsonl").read_text().splitlines()), 2)
        gold = adj.build_gold(primary, decisions, hashes, todo)
        self.assertEqual([g["url_hash"] for g in gold], ["a", "b"])                      # bài thừa không vào gold
        self.assertEqual(gold[1]["events"], ["mna"])                                     # quyết định mới nhất
        self.assertEqual([g["source_label"] for g in gold], ["agreed:hoang", "adjudicated:primary"])
        self.assertTrue(all(g["annotator"] == "gold-v1" for g in gold))
        json.dumps(gold)


if __name__ == "__main__":
    unittest.main()
