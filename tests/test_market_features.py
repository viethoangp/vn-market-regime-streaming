"""Feature của phiên t không được dùng giá sau t, và chỉ cần WINDOW phiên cuối. Dữ liệu giả, không cần data/."""
import unittest

import numpy as np
import pandas as pd

from features.market import FEATURES, MIN_STOCKS, VOL_GAP_FEATURES, WINDOW, market_features, vol_gap_features
from features.regime_labels import regime_labels


def fake_market(n_days: int = 420, n_stocks: int = 40) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(0)
    d = pd.bdate_range("2021-01-04", periods=n_days)

    def bars(t: str) -> pd.DataFrame:
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.015, n_days)))
        w = np.abs(rng.normal(0, 0.005, n_days))
        return pd.DataFrame({"ticker": t, "date": d, "open": c, "high": c * (1 + w), "low": c * (1 - w), "close": c,
                             "value": rng.lognormal(10, 0.3, n_days), "no_trade": False, "suspect_jump": False})

    stocks = pd.concat([bars(f"S{i:02d}") for i in range(n_stocks)], ignore_index=True)
    gap = (stocks["ticker"] == "S00") & stocks["date"].isin(d[300:308])   # một mã nghỉ vài phiên
    return bars("VNINDEX"), stocks[~gap].reset_index(drop=True)


class MarketFeatureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ix, cls.st = fake_market()
        cls.full = market_features(cls.ix, cls.st)

    def test_complete_after_warmup(self):
        self.assertEqual(list(self.full.columns), FEATURES)
        self.assertFalse(self.full.iloc[WINDOW:].isna().any().any())

    def test_no_lookahead_and_window_is_enough(self):
        for i in (WINDOW, 305, 330, 419):
            t = self.full.index[i]
            days = self.full.index[i - WINDOW + 1:i + 1]
            cut = market_features(self.ix[self.ix.date.isin(days)], self.st[self.st.date.isin(days)])
            np.testing.assert_allclose(cut.loc[t].to_numpy(), self.full.loc[t].to_numpy(), rtol=1e-8, atol=1e-12)

    def test_future_change_does_not_leak(self):
        t = self.full.index[350]
        ix, st = self.ix.copy(), self.st.copy()
        for df in (ix, st):
            df.loc[df.date > t, ["open", "high", "low", "close", "value"]] *= 3
        pd.testing.assert_frame_equal(market_features(ix, st).loc[:t], self.full.loc[:t])

    def test_too_few_stocks_gives_nan(self):
        few = self.st[self.st.ticker < f"S{MIN_STOCKS - 1:02d}"]
        self.assertTrue(market_features(self.ix, few)["adv1"].isna().all())


class VolGapFeatureTest(unittest.TestCase):
    """vol_gap dùng đúng ngưỡng high_vol của nhãn, chỉ dùng quá khứ, và WINDOW phiên là đủ (để Spark tính được)."""

    @classmethod
    def setUpClass(cls):
        cls.ix, _ = fake_market()
        cls.full = vol_gap_features(cls.ix)

    def test_matches_label_threshold(self):
        close = self.ix.set_index("date")["close"]
        for h in (5, 20):
            lab = regime_labels(close, h)
            rv = np.sqrt((np.log(close).diff() ** 2).rolling(h).mean())
            expect = np.log(rv / lab["vol_thr"])
            pd.testing.assert_series_equal(self.full[f"vol_gap{h}"], expect, check_names=False)

    def test_window_is_enough_and_no_lookahead(self):
        self.assertEqual(list(self.full.columns), VOL_GAP_FEATURES)
        self.assertFalse(self.full.iloc[WINDOW - 1:].isna().any().any())
        for i in (WINDOW - 1, 350, 419):
            t = self.full.index[i]
            cut = vol_gap_features(self.ix.iloc[i - WINDOW + 1:i + 1])
            np.testing.assert_allclose(cut.loc[t].to_numpy(), self.full.loc[t].to_numpy(), rtol=1e-10)
        ix = self.ix.copy()
        t = self.full.index[350]
        ix.loc[ix.date > t, "close"] *= 3
        pd.testing.assert_frame_equal(vol_gap_features(ix).loc[:t], self.full.loc[:t])


if __name__ == "__main__":
    unittest.main()
