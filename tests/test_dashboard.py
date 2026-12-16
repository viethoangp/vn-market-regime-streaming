import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from dashboard import data

APP = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"


def _fc(rows):
    return data.normalize_forecasts(pd.DataFrame(rows))


def _row(date, h=5, label="bull", **kw):
    p = {c: 0.1 for c in data.CLASSES}
    p[label] = 0.7
    return {"session_date": date, "horizon": h, "model_id": "m", "label": label,
            **{f"p_{c}": v for c, v in p.items()}, **kw}


class DashboardDataTest(unittest.TestCase):
    def test_normalize_computes_end_to_end_latency(self):
        df = _fc([_row("2026-11-02", feature_at="2026-12-08T10:00:00+00:00",
                       created_at="2026-12-08T10:00:02.5+00:00"), _row("2026-11-03")])
        self.assertAlmostEqual(df["e2e_s"].iloc[0], 2.5)
        self.assertTrue(pd.isna(df["e2e_s"].iloc[1]))

    def test_with_realized_and_scoreboard(self):
        fc = _fc([_row("2026-11-02", label="bull"), _row("2026-11-03", label="bear"), _row("2026-11-04", label="bull")])
        realized = pd.DataFrame({"session_date": pd.to_datetime(["2026-11-02", "2026-11-03", "2026-11-04"]),
                                 "horizon": [5, 5, 5], "realized": ["bull", "bull", None], "label_end_date": None})
        out = data.with_realized(fc, realized)
        self.assertEqual(out["hit"].tolist()[:2], [True, False])
        self.assertTrue(pd.isna(out["hit"].iloc[2]))
        s = data.scoreboard(out)
        self.assertEqual((s["scored"], s["hits"], s["pending"], s["accuracy"]), (2, 1, 1, 0.5))

    def test_scoreboard_without_labels(self):
        empty = pd.DataFrame({"session_date": pd.Series(dtype="datetime64[ns]"), "horizon": pd.Series(dtype="int64"),
                              "realized": pd.Series(dtype=object)})
        out = data.with_realized(_fc([_row("2026-12-08")]), empty)
        self.assertIsNone(data.scoreboard(out)["accuracy"])

    def test_load_daily_keeps_latest_record(self):
        recs = [{"date": "2026-12-05", "horizon": 5, "model_id": "m", "label": lab,
                 "proba": {c: 0.25 for c in data.CLASSES}, "mode": "live", "via": "local", "created_at": ts}
                for lab, ts in [("bull", "2026-12-05T09:00:00+00:00"), ("bear", "2026-12-06T09:00:00+00:00")]]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "daily.jsonl"
            p.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
            df = data.load_daily(p)
        self.assertEqual(len(df), 1)
        self.assertEqual(df["label"].iloc[0], "bear")

    def test_latency_summary_skips_missing_columns(self):
        df = _fc([_row("2026-11-02", server_ms=4.0, latency_ms=10.0),
                  _row("2026-11-03", server_ms=6.0, latency_ms=12.0)])
        lat = data.latency_summary(df)
        self.assertEqual(lat["chỉ số"].tolist(), ["API xử lý (ms)", "Request từ Spark (ms)"])
        self.assertEqual(lat["p50"].tolist(), [5.0, 11.0])

    def test_tracks_and_comparison(self):
        df = _fc([_row("2026-11-02", model_id="lgbm-h5-regime-v1-v1"),
                  _row("2026-11-02", label="bear", model_id="lgbm-h5-regime-v1-full-v1"),
                  _row("2026-11-03", model_id="lgbm-h5-regime-v1-v1")])
        self.assertEqual(df["track"].tolist(), ["price", "full", "price"])
        cmp = data.compare_tracks(df)
        self.assertEqual(cmp["session_date"].dt.strftime("%Y-%m-%d").tolist(), ["2026-11-03", "2026-11-02"])
        self.assertEqual(cmp.loc[1, ["label_price", "label_full", "same"]].tolist(), ["bull", "bear", False])
        self.assertTrue(pd.isna(cmp.loc[0, "label_full"]) and pd.isna(cmp.loc[0, "same"]))
        self.assertAlmostEqual(cmp.loc[1, "p_full"], 0.7)


class DashboardAppTest(unittest.TestCase):
    def test_app_renders(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(APP), default_timeout=60)
        at.run()
        self.assertFalse(at.exception, [e.message for e in at.exception])
        self.assertIn("Nguồn dự báo", [s.label for s in at.selectbox])
        for source in at.selectbox[0].options:          # every source renders without an exception
            at.selectbox[0].select(source).run()
            self.assertFalse(at.exception, (source, [e.message for e in at.exception]))


if __name__ == "__main__":
    unittest.main()
