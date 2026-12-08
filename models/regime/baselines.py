"""Baseline regime chỉ dùng giá, chấm trên 5 kỳ val walk-forward (không đụng tới tập test).

Dự báo của cả 5 kỳ được gộp lại rồi mới tính chỉ số, vì vài kỳ thiếu hẳn một lớp.

- prior       : luôn dự báo theo tần suất lớp trong train
- last_label  : lặp lại nhãn mới nhất đã biết tại t (nhãn của phiên t-H)
- hmm         : Gaussian HMM 4 trạng thái trên (r1, log rv20), fit không giám sát trên các phiên trước kỳ val; xác suất trạng thái
                tại t chỉ dùng dữ liệu tới t (lọc xuôi); trạng thái -> nhãn bằng tần suất trong train
- logreg      : hồi quy logistic chuẩn hóa, trọng số lớp cân bằng
- lightgbm    : vài cấu hình nhỏ; cấu hình tốt nhất trên val có điểm hơi lạc quan vì chọn trên chính val

Chạy: .venv/bin/python -m models.regime.baselines [--no-log]
"""
import argparse
import itertools
import json
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from scipy.special import logsumexp
from scipy.stats import multivariate_normal
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from eval.metrics import evaluate, log_runs
from eval.splits import SEED, Split, load_labels, walk_forward
from features.market import load_market_features
from features.regime_labels import CLASSES, LABEL_VERSION

Y = {c: i for i, c in enumerate(CLASSES)}


def align(proba: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """Train có thể thiếu một lớp: đưa về đủ 4 cột theo CLASSES."""
    out = np.zeros((len(proba), len(CLASSES)))
    out[:, np.asarray(classes, dtype=int)] = proba
    return out


def xy(s: Split, feats: pd.DataFrame):
    tr, ev = feats.loc[s.train["date"]], feats.loc[s.evaluation["date"]]
    return tr, s.train["label"].map(Y).to_numpy(), ev


def prior(s: Split, feats: pd.DataFrame, lab: pd.DataFrame, h: int) -> np.ndarray:
    p = s.train["label"].value_counts(normalize=True).reindex(CLASSES, fill_value=0).to_numpy()
    return np.tile(p, (len(s.evaluation), 1))


def last_label(s: Split, feats: pd.DataFrame, lab: pd.DataFrame, h: int) -> np.ndarray:
    # Nhãn của phiên u chỉ biết được khi đã qua phiên u+H, tức label_end_date <= t.
    known = lab.sort_values("label_end_date")
    m = pd.merge_asof(s.evaluation[["date"]], known[["label_end_date", "label"]], left_on="date", right_on="label_end_date")
    return np.eye(len(CLASSES))[m["label"].map(Y).to_numpy()]


def filtered_states(hmm: GaussianHMM, x: np.ndarray) -> np.ndarray:
    """P(state_t | x_1..x_t). Không dùng hmm.predict_proba vì hàm đó nhìn cả chuỗi, gồm tương lai."""
    logb = np.column_stack([multivariate_normal.logpdf(x, hmm.means_[k], hmm.covars_[k]) for k in range(hmm.n_components)])
    with np.errstate(divide="ignore"):
        loga, a = np.log(hmm.transmat_), np.log(hmm.startprob_)
    out = np.empty_like(logb)
    for t in range(len(x)):
        a = logb[t] + (a if t == 0 else logsumexp(a[:, None] + loga, axis=0))
        a = a - logsumexp(a)
        out[t] = a
    return np.exp(out)


def hmm(s: Split, feats: pd.DataFrame, lab: pd.DataFrame, h: int) -> np.ndarray:
    obs = pd.DataFrame({"r1": feats["r1"], "lrv": np.log(feats["rv20"])}).dropna()
    past = obs[obs.index < s.eval_start]
    mu, sd = past.mean(), past.std()
    fits = [GaussianHMM(4, covariance_type="full", n_iter=200, random_state=SEED + i, min_covar=1e-3).fit(((past - mu) / sd).to_numpy())
            for i in range(5)]
    best = max(fits, key=lambda m: m.score(((past - mu) / sd).to_numpy()))
    st = pd.DataFrame(filtered_states(best, ((obs - mu) / sd).to_numpy()), index=obs.index)
    onehot = np.eye(len(CLASSES))[s.train["label"].map(Y).to_numpy()]
    joint = st.loc[s.train["date"]].to_numpy().T @ onehot + 1.0      # cộng 1 để trạng thái hiếm không cho xác suất 0
    cond = joint / joint.sum(axis=1, keepdims=True)
    return st.loc[s.evaluation["date"]].to_numpy() @ cond


def logreg(s: Split, feats: pd.DataFrame, lab: pd.DataFrame, h: int, C: float = 0.1) -> np.ndarray:
    x, y, xe = xy(s, feats)
    m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000))
    return align(m.fit(x, y).predict_proba(xe), m[-1].classes_)


def make_lightgbm(**params) -> lgb.LGBMClassifier:
    """Phần cố định của LightGBM; params là phần được dò trên val (n_estimators, num_leaves, min_child_samples)."""
    return lgb.LGBMClassifier(objective="multiclass", class_weight="balanced", learning_rate=0.03, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.6, reg_lambda=5.0, random_state=SEED, n_jobs=4, deterministic=True,
                              force_row_wise=True, verbose=-1, **params)


def lightgbm(s: Split, feats: pd.DataFrame, lab: pd.DataFrame, h: int, **params) -> np.ndarray:
    x, y, xe = xy(s, feats)
    m = make_lightgbm(**params)
    return align(m.fit(x, y).predict_proba(xe), m.classes_)


CONFIGS = [(prior, {}), (last_label, {}), (hmm, {}), (logreg, {"C": 0.01}), (logreg, {"C": 0.1})] + [
    (lightgbm, {"n_estimators": n, "num_leaves": leaf, "min_child_samples": m})
    for n, leaf, m in itertools.product((100, 300), (4, 8), (20, 50))]


def run(log: bool) -> pd.DataFrame:
    feats = load_market_features()
    rows = []
    for h in (20, 5):
        lab = load_labels(h)
        folds = walk_forward(lab)
        y = np.concatenate([s.evaluation["label"].to_numpy(dtype=object) for s in folds])
        for fn, params in CONFIGS:
            proba = np.vstack([fn(s, feats, lab, h, **params) for s in folds])
            rows.append({"label_version": LABEL_VERSION, "horizon": h, "eval_set": "val_pooled", "model": f"market_{fn.__name__}",
                         "params": json.dumps(params), **evaluate(y, proba, h)})
    return log_runs(rows) if log else pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--no-log", action="store_true", help="không ghi vào eval/runs.csv")
    args = ap.parse_args()
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 70)
    df = run(log=not args.no_log)
    cols = ["horizon", "model", "params", "macro_f1", "macro_f1_lo", "macro_f1_hi", "balanced_acc", "brier", *[f"f1_{c}" for c in CLASSES]]
    print(df[cols].round(3).to_string(index=False))
