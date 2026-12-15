import unittest

import pandas as pd

from models.news.data import TEST_START, VAL_START, clean_record, sent_class, split_of


def rec(events, targets=(), status="ok", errors=()):
    return {"url_hash": "h", "source": "cafef", "published_date": "2024-01-02", "status": status,
            "events": list(events), "targets": list(targets), "errors": list(errors)}


def tgt(target, score, type_="ticker"):
    return {"target": target, "type": type_, "score": score}


class CleanRecordTest(unittest.TestCase):
    def test_ok_passthrough_and_none_target(self):
        r = clean_record(rec(["earnings"], [tgt("FPT", 1), tgt("none", 0, "other")]))
        self.assertEqual(r["event"], "earnings")
        self.assertEqual(r["targets"], [tgt("FPT", 1)])
        self.assertEqual(r["fixed_by"], "")

    def test_invalid_none_with_other(self):
        r = clean_record(rec(["legal", "none"], [tgt("STB", -2)], "invalid", ["none không chọn cùng loại khác"]))
        self.assertEqual(r["events"], ["legal"])
        self.assertEqual(r["fixed_by"], "drop_none")

    def test_duplicate_targets(self):
        r = clean_record(rec(["mna"], [tgt("VIC", 1), tgt("VIC", 1), tgt("VHM", 1), tgt("VHM", -1)], "invalid",
                             ["đối tượng bị trùng"]))
        self.assertEqual(r["targets"], [tgt("VIC", 1)])          # trùng cùng điểm giữ một; khác điểm bỏ

    def test_other_errors_dropped(self):
        self.assertIsNone(clean_record(rec(["x"], status="invalid", errors=["JSON lỗi: ..."])))

    def test_sent_class(self):
        self.assertEqual([sent_class(s) for s in (-2, -1, 0, 1, 2)], ["neg", "neg", "neu", "pos", "pos"])


class SplitTest(unittest.TestCase):
    def test_time_split(self):
        d = pd.Series(pd.to_datetime(["2024-07-31", str(VAL_START.date()), "2025-01-31", str(TEST_START.date())]))
        self.assertEqual(split_of(d).tolist(), ["train", "val", "val", "silver_test"])


if __name__ == "__main__":
    unittest.main()
