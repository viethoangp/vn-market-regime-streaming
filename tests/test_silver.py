import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from labeling import silver
from labeling.store import build_catalog, load_schema, load_stocks


class SilverTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schema, cls.stocks = load_schema(), load_stocks()
        cls.catalog = build_catalog(cls.schema, cls.stocks)

    def test_prompt_follows_guideline_and_schema(self):
        g = silver.guideline_text()
        self.assertIn("## 2. Các loại sự kiện", g)
        self.assertIn("## 4. Ví dụ", g)
        self.assertNotIn("## 5.", g)
        self.assertNotIn("guideline_examples.txt", g)
        p = silver.build_prompt(self.schema, self.stocks, g)
        for e in self.schema["events"]:
            self.assertIn(e["code"], p)
        for ind in self.schema["industries"]:
            self.assertIn(ind, p)
        self.assertIn("HPG (Tập đoàn Hòa Phát)", p)
        self.assertIn("ACB (Ngân hàng Á Châu)", p)
        self.assertIn("MBB (Ngân hàng Quân đội; còn gọi: MB, MBBank", p)
        self.assertIn("BVH (Bảo Việt; không phải: BVBank", p)
        self.assertNotIn("còn gọi: Vingroup", p)   # alias trùng tên thì bỏ

    def test_aliases_only_known_tickers(self):
        aliases = silver.load_aliases()
        known = set(self.stocks["ticker"])
        self.assertLessEqual(set(aliases["aliases"]) | set(aliases["not"]), known)

    def test_prompt_id_changes_with_guideline(self):
        a = silver.build_prompt(self.schema, self.stocks, "guideline A")
        b = silver.build_prompt(self.schema, self.stocks, "guideline B")
        self.assertNotEqual(silver.prompt_id(a), silver.prompt_id(b))
        self.assertEqual(silver.prompt_id(a), silver.prompt_id(silver.build_prompt(self.schema, self.stocks, "guideline A")))

    def test_parse_output_normalizes_targets(self):
        raw = json.dumps({"rationale": "x", "events": ["earnings"], "hard": False, "needs_body": False,
                          "targets": [{"target": "hpg", "score": 1}, {"target": "Ngân hàng", "score": -1},
                                      {"target": "Công ty ABC", "score": 2}]})
        p = silver.parse_output(raw, self.catalog, self.schema)
        self.assertEqual(p["errors"], [])
        self.assertEqual([(t["target"], t["type"]) for t in p["targets"]],
                         [("HPG", "ticker"), ("Ngân hàng", "industry"), ("Công ty ABC", "other")])
        m = silver.parse_output(raw.replace("C\\u00f4ng ty ABC", "market"), self.catalog, self.schema)
        self.assertEqual(m["targets"][2], {"target": "MARKET", "type": "market", "score": 2})

    def test_parse_output_reports_errors(self):
        self.assertTrue(silver.parse_output("{not json", self.catalog, self.schema)["errors"])
        p = silver.parse_output(json.dumps({"events": ["none", "earnings"], "targets": [{"target": "HPG", "score": 5}]}),
                                self.catalog, self.schema)
        self.assertTrue(any("none" in e for e in p["errors"]))
        self.assertTrue(any("sentiment" in e for e in p["errors"]))

    def test_label_one_retries_once_on_invalid_output(self):
        good = json.dumps({"rationale": "r", "events": ["none"], "targets": [], "hard": False, "needs_body": False})
        replies = iter([{"message": {"content": "{bad"}}, {"message": {"content": good}, "eval_count": 9}])
        row = SimpleNamespace(title="t", sapo="s")
        res = silver.label_one(row, "sys", {}, self.catalog, self.schema, call=lambda *a: next(replies))
        self.assertEqual(len(res["attempts"]), 2)
        self.assertEqual(res["parsed"]["errors"], [])

    def test_sample_is_stratified_and_excludes_nothing_extra(self):
        idx = [f"h{i}" for i in range(400)]
        months = [f"2024-{m:02d}-01" for m in range(1, 5)] * 100
        df = pd.DataFrame({"published_date": months, "source": "cafef"}, index=pd.Index(idx, name="url_hash"))
        s = silver.select_sample(df, 40)
        self.assertEqual(len(s), 40)
        self.assertEqual(s["published_date"].str[:7].value_counts().tolist(), [10, 10, 10, 10])
        self.assertEqual(s["url_hash"].nunique(), 40)

    def test_real_sample_excludes_gold_pool(self):
        sample = pd.read_csv(silver.SAMPLE_PATH, dtype={"url_hash": str})
        pool = pd.read_csv(silver.POOL_PATH, dtype={"url_hash": str})
        self.assertFalse(set(sample["url_hash"]) & (set(pool["url_hash"]) | silver.excluded()))

    def test_done_hashes_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "out.jsonl"
            self.assertEqual(silver.done_hashes(p), set())
            p.write_text('{"url_hash": "a"}\n{"url_hash": "b"}\n', encoding="utf-8")
            self.assertEqual(silver.done_hashes(p), {"a", "b"})


if __name__ == "__main__":
    unittest.main()
