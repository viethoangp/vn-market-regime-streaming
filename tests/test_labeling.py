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
        ok = [{"target": "HPG", "type": "ticker", "score": 1}]
        self.assertEqual(store.validate(["earnings"], ok, self.schema), [])
        self.assertTrue(store.validate([], ok, self.schema))
        self.assertTrue(store.validate(["none", "earnings"], [], self.schema))
        self.assertTrue(store.validate(["earnings", "dividend", "mna", "legal"], [], self.schema))
        self.assertTrue(store.validate(["earnings"], ok * 2, self.schema))
        self.assertTrue(store.validate(["earnings"], [{"target": "HPG", "type": "ticker", "score": 3}], self.schema))
        self.assertTrue(store.validate(["earnings"], [{"target": "HPG", "type": "abc", "score": 1}], self.schema))

    def test_clean_targets_canonical(self):
        stocks = pd.DataFrame({"ticker": ["HPG", "VCB"], "company_name": ["Công ty Cổ phần Tập đoàn Hòa Phát", "Ngân hàng X"]})
        cat = store.build_catalog(self.schema, stocks)
        self.assertIn("HPG · Tập đoàn Hòa Phát", cat)
        rows = [("HPG · Tập đoàn Hòa Phát", 1), (None, 2), (" market ", -1), ("ngân  hàng", 0), ("Ngành: Bán lẻ", 1),
                ("abc", 0), ("Vietjet Air", -1)]
        got = store.clean_targets(rows, cat, self.schema)
        self.assertEqual(got, [{"target": "HPG", "type": "ticker", "score": 1}, {"target": "MARKET", "type": "market", "score": -1},
                               {"target": "Ngân hàng", "type": "industry", "score": 0},
                               {"target": "Bán lẻ", "type": "industry", "score": 1}, {"target": "ABC", "type": "other", "score": 0},
                               {"target": "Vietjet Air", "type": "other", "score": -1}])
        self.assertEqual([store.label_of(t, cat) for t in got[:2]], ["HPG · Tập đoàn Hòa Phát", "MARKET · cả thị trường"])
        self.assertEqual(store.label_of(got[-1], cat), "Vietjet Air")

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

    def test_guideline_matches_schema(self):
        import re
        text = (Path(store.__file__).parent / "guideline.md").read_text(encoding="utf-8")
        self.assertIn(f"**Phiên bản:** {self.schema['guideline_version']}", text)
        codes = re.findall(r"^\| `(\w+)` \|", text.split("## 2.")[1].split("## 3.")[0], flags=re.M)
        self.assertEqual(codes, [e["code"] for e in self.schema["events"]])
        groups = set(self.schema["event_groups"])
        self.assertTrue(all(e["group"] in groups for e in self.schema["events"]))
        used = set(re.findall(r"`(\w+)`", text.split("## 4.")[1].split("## 5.")[0]))
        self.assertLessEqual(used & {"interest_rate", "fx"}, set())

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

    def test_password_gate(self):
        from streamlit.testing.v1 import AppTest
        with mock.patch.dict("os.environ", {"LABEL_APP_PASSWORD": "s3cret"}):
            at = AppTest.from_file(str(Path(store.__file__).with_name("app.py")), default_timeout=60)
            at.run()
            self.assertEqual([t.label for t in at.text_input], ["Mật khẩu"])     # chưa thấy ô tên người gán
            at.text_input[0].input("sai").run()
            self.assertTrue(at.error)
            at.text_input[0].input("s3cret").run()
            self.assertFalse(at.exception)
            self.assertIn("Tên người gán (không dấu, ví dụ: hoang)", [t.label for t in at.sidebar.text_input])

    def test_label_one_article(self):
        from streamlit.testing.v1 import AppTest
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(store, "ANN_DIR", Path(tmp)), \
                mock.patch.dict("os.environ", {"LABEL_APP_PASSWORD": ""}):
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
            at.selectbox[0].set_value("HPG · Tập đoàn Hòa Phát")
            at.selectbox[1].set_value("Ngành: Bán lẻ")
            at.checkbox[1].check()
            at.button[0].click().run()
            self.assertFalse(at.exception)
            rec = store.latest("tester")[first]
            self.assertEqual((rec["events"], rec["targets"], rec["needs_body"], rec["guideline_version"]),
                             (["earnings"], [{"target": "HPG", "type": "ticker", "score": 0},
                                             {"target": "Bán lẻ", "type": "industry", "score": 0}], True, self.schema_version()))
            self.assertTrue(any(c.value.startswith("Bài 2/") for c in at.caption))
            next(b for b in at.button if b.label.startswith("←")).click().run()   # quay lại: hiện lại đúng nhãn cũ
            self.assertTrue(any(c.value.startswith("Bài 1/") for c in at.caption))
            self.assertEqual((at.selectbox[0].value, at.selectbox[1].value), ("HPG · Tập đoàn Hòa Phát", "Ngành: Bán lẻ"))
            self.assertTrue(at.checkbox[1].value)

    @staticmethod
    def schema_version() -> str:
        return store.load_schema()["guideline_version"]


if __name__ == "__main__":
    unittest.main()
