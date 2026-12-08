import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from features.market import FEATURES
from features.regime_labels import CLASSES
from models.regime.artifact import load_model, save_model
from models.regime.baselines import make_lightgbm
from serving.regime_api import create_app


def fit(classes: list[int], seed: int = 0):
    rng = np.random.default_rng(seed)
    x = pd.DataFrame(rng.normal(size=(300, len(FEATURES))), columns=FEATURES)
    y = np.resize(classes, 300)
    x.loc[y == classes[0], "r20"] += 2           # cho model học được gì đó
    return make_lightgbm(n_estimators=20, num_leaves=4).fit(x, y), x


def meta(model_id: str, horizon: int, trained_at: str = "2026-12-08T00:00:00+00:00") -> dict:
    return {"model_id": model_id, "horizon": horizon, "label_version": "test", "features": FEATURES, "trained_at": trained_at}


class RegimeApiTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.clf20, self.x = fit([0, 1, 2, 3])
        save_model(self.clf20, meta("m20", 20), self.dir)
        self.clf5, _ = fit([0, 2, 3], seed=1)        # train thiếu lớp bear
        save_model(self.clf5, meta("m5", 5), self.dir)

    def tearDown(self):
        self.tmp.cleanup()

    def body(self, horizon: int, rows: pd.DataFrame) -> dict:
        return {"horizon": horizon, "rows": [{"date": f"2026-12-{i + 1:02d}", "features": r.to_dict()}
                                             for i, (_, r) in enumerate(rows.iterrows())]}

    def test_api_matches_direct_model(self):
        rows = self.x.iloc[:7]
        with TestClient(create_app(self.dir)) as c:
            r = c.post("/predict", json=self.body(20, rows))
        self.assertEqual(r.status_code, 200)
        self.assertIn("X-Process-Time-Ms", r.headers)
        got = np.array([[p["proba"][k] for k in CLASSES] for p in r.json()["predictions"]])
        np.testing.assert_allclose(got, self.clf20.predict_proba(rows), atol=1e-12)
        self.assertEqual(r.json()["model_id"], "m20")

    def test_missing_class_is_aligned(self):
        rows = self.x.iloc[:3]
        with TestClient(create_app(self.dir)) as c:
            preds = c.post("/predict", json=self.body(5, rows)).json()["predictions"]
        direct = self.clf5.predict_proba(rows)
        for p, d in zip(preds, direct):
            self.assertEqual(p["proba"]["bear"], 0.0)
            np.testing.assert_allclose([p["proba"][k] for k in ("bull", "sideways", "high_vol")], d, atol=1e-12)

    def test_null_feature_is_nan(self):
        rows = self.x.iloc[:1].copy()
        body = self.body(20, rows)
        body["rows"][0]["features"]["breadth_ma50"] = None
        rows["breadth_ma50"] = np.nan
        with TestClient(create_app(self.dir)) as c:
            p = c.post("/predict", json=body).json()["predictions"][0]
        np.testing.assert_allclose([p["proba"][k] for k in CLASSES], self.clf20.predict_proba(rows)[0], atol=1e-12)

    def test_rejects_bad_requests(self):
        rows = self.x.iloc[:1]
        with TestClient(create_app(self.dir)) as c:
            bad = self.body(20, rows)
            del bad["rows"][0]["features"]["r1"]
            bad["rows"][0]["features"]["r1_typo"] = 0.0
            r = c.post("/predict", json=bad)
            self.assertEqual(r.status_code, 422)
            self.assertEqual(r.json()["detail"], {"date": "2026-12-01", "missing": ["r1"], "unknown": ["r1_typo"]})
            self.assertEqual(c.post("/predict", json=self.body(1, rows)).status_code, 404)
            self.assertEqual(c.post("/predict", json={**self.body(5, rows), "model_id": "m20"}).status_code, 422)
            self.assertEqual(c.post("/predict", json={"horizon": 20, "rows": []}).status_code, 422)
            self.assertEqual(c.get("/health").json(), {"status": "ok", "n_models": 2})

    def test_artifact_is_not_overwritten_and_checked(self):
        with self.assertRaises(FileExistsError):
            save_model(self.clf20, meta("m20", 20), self.dir)
        (self.dir / "m20" / "model.txt").write_text((self.dir / "m20" / "model.txt").read_text() + "\n")
        with self.assertRaises(ValueError):
            load_model(self.dir / "m20")

    def test_latest_model_per_horizon(self):
        save_model(self.clf20, meta("m20b", 20, "2026-12-09T00:00:00+00:00"), self.dir)
        with TestClient(create_app(self.dir)) as c:
            self.assertEqual(c.post("/predict", json=self.body(20, self.x.iloc[:1])).json()["model_id"], "m20b")


if __name__ == "__main__":
    unittest.main()
