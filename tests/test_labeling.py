import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from labeling import store
from labeling.select_gold import select


class LabelingStoreTest(unittest.TestCase):
    def setUp(self):
        self.schema = store.load_schema()
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_validate(self):
        ok = [{"target": "HPG", "score": 1}]
        self.assertEqual(store.validate(["earnings"], ok, self.schema), [])
        self.assertTrue(store.validate([], ok, self.schema))
        self.assertTrue(store.validate(["none", "earnings"], [], self.schema))
        self.assertTrue(store.validate(["earnings", "dividend", "mna", "legal"], [], self.schema))
        self.assertTrue(store.validate(["earnings"], ok * 2, self.schema))
        self.assertTrue(store.validate(["earnings"], [{"target": "HPG", "score": 3}], self.schema))

    def test_clean_targets(self):
        got = store.clean_targets([(" hpg ", 1), ("", 2), ("market", -1), ("Ngân  hàng", 0)])
        self.assertEqual(got, [{"target": "HPG", "score": 1}, {"target": "MARKET", "score": -1}, {"target": "Ngân hàng", "score": 0}])

    def test_latest_wins_and_append_only(self):
        store.append("a", {"url_hash": "x", "events": ["none"]}, self.dir)
        store.append("a", {"url_hash": "x", "events": ["earnings"]}, self.dir)
        self.assertEqual(store.latest("a", self.dir)["x"]["events"], ["earnings"])
        self.assertEqual(len((self.dir / "a.jsonl").read_text().splitlines()), 2)

    def test_queue_shares_trial_and_overlap_only(self):
        pool = pd.DataFrame({"order": range(5), "url_hash": list("tobcd"), "set": ["trial", "gold", "gold", "gold", "gold"],
                             "overlap": [False, True, False, False, False]})
        labels = {"a": {"t": {}, "o": {}, "b": {}}, "me": {"c": {}}, "z": {"c": {}}}
        self.assertEqual(store.queue(pool, "me", labels), ["t", "o", "c", "d"])

    def test_suggest_targets(self):
        tk = {"HPG", "MWG"}
        self.assertEqual(store.suggest_targets("HPG lãi lớn, VN-Index tăng; ABC không có", tk), ["HPG", "MARKET"])
        self.assertEqual(store.suggest_targets("MWG mua cổ phiếu quỹ", tk), ["MWG"])

    def test_normalize_annotator(self):
        self.assertEqual(store.normalize_annotator(" Hoang P "), "hoang_p")
        with self.assertRaises(ValueError):
            store.normalize_annotator("Hoàng")

    def test_select_gold_is_stratified_and_disjoint(self):
        d = pd.date_range("2021-01-01", "2021-06-30").strftime("%Y-%m-%d")
        df = pd.DataFrame({"published_date": d.repeat(3), "source": "cafef"}, index=[f"h{i}" for i in range(len(d) * 3)])
        pool = select(df, 10, 60, 5)
        gold = pool[pool["set"] == "gold"]
        self.assertEqual(gold["published_date"].str[:7].value_counts().tolist(), [10] * 6)
        self.assertFalse(set(gold["url_hash"]) & set(pool[pool["set"] == "trial"]["url_hash"]))
        self.assertEqual(int(pool["overlap"].sum()), 5)
        pd.testing.assert_frame_equal(pool, select(df.sample(frac=1, random_state=1), 10, 60, 5))


class LabelingAppTest(unittest.TestCase):
    """Chạy app thật trên pool thật, ghi nhãn vào thư mục tạm."""

    def test_label_one_article(self):
        from streamlit.testing.v1 import AppTest
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(store, "ANN_DIR", Path(tmp)):
            at = AppTest.from_file(str(Path(store.__file__).with_name("app.py")), default_timeout=60)
            at.query_params["u"] = "tester"
            at.run()
            self.assertFalse(at.exception)
            first = store.queue(pd.read_csv(store.POOL_PATH, dtype={"url_hash": str}), "tester", {})[0]
            at.multiselect[0].set_value(["none", "earnings"])
            at.button[0].click().run()               # nút submit của form
            self.assertTrue(at.error)                # none đi cùng loại khác
            self.assertFalse(store.latest("tester"))
            at.multiselect[0].set_value(["earnings"])
            at.text_input[1].set_value("hpg")
            at.button[0].click().run()
            self.assertFalse(at.exception)
            rec = store.latest("tester")[first]
            self.assertEqual((rec["events"], rec["targets"], rec["guideline_version"]),
                             (["earnings"], [{"target": "HPG", "score": 0}], self.schema_version()))
            self.assertTrue(any(c.value.startswith("Bài 2/") for c in at.caption))

    @staticmethod
    def schema_version() -> str:
        return store.load_schema()["guideline_version"]


if __name__ == "__main__":
    unittest.main()
