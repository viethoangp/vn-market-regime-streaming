"""Lưu và nạp model regime đã train, kèm metadata. Dùng chung cho FastAPI (served) và Spark (embedded).

Mỗi model là một thư mục <MODEL_DIR>/<model_id>/ gồm:
- model.txt : LightGBM Booster dạng text                       (model_type "lightgbm", v1)
  hoặc params.json : tham số model hai tầng dạng JSON          (model_type "two_stage_logit", v2, từ 16/12)
- meta.json : model_id, horizon, label_version, danh sách feature (đúng thứ tự), lớp, khoảng train, tham số,
              git commit lúc train, sha256 của file model

Model hai tầng (models/regime/two_stage.py) lưu median điền thiếu, mean/scale chuẩn hóa, hệ số và intercept của từng
hồi quy logistic, dự báo bằng numpy (không pickle). Mỗi model có cách chọn nhãn riêng (decide): v1 lấy argmax, v2 lấy
argmax(p / π) với π là tỷ lệ lớp trong train (STAGE1_PLAN.md mục 0a, vòng hai).

Thư mục model không đưa lên git (nằm trong data/). Train lại được bằng models/regime/train.py.
"""
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from features.regime_labels import CLASSES
from ingest.config import DATA_DIR, _path

MODEL_DIR = _path("REGIME_MODEL_DIR", str(DATA_DIR / "models" / "regime"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_model(clf: lgb.LGBMClassifier, meta: dict, model_dir: Path = MODEL_DIR) -> Path:
    """Không ghi đè: model_id đã có thì báo lỗi, muốn train lại phải đổi phiên bản."""
    out = model_dir / meta["model_id"]
    if out.exists():
        raise FileExistsError(f"{out} đã có; đổi phiên bản model nếu muốn train lại")
    out.mkdir(parents=True)
    clf.booster_.save_model(out / "model.txt")
    meta = {**meta, "classes": CLASSES, "class_index": [int(c) for c in clf.classes_], "sha256": _sha256(out / "model.txt")}
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str))
    return out


@dataclass
class RegimeModel:
    meta: dict
    booster: lgb.Booster

    @property
    def model_id(self) -> str:
        return self.meta["model_id"]

    @property
    def horizon(self) -> int:
        return int(self.meta["horizon"])

    @property
    def features(self) -> list[str]:
        return self.meta["features"]

    @property
    def track(self) -> str:
        """Nhánh dự báo: "price" (chỉ feature giá, model chính, mặc định với model cũ không ghi track) hoặc "full"
        (giá + sự kiện + sentiment + entity từ tin, chạy song song để minh họa)."""
        return self.meta.get("track", "price")

    def decide(self, proba: np.ndarray) -> list[str]:
        """Nhãn từ xác suất: argmax (cách chọn của v1)."""
        return [CLASSES[i] for i in np.asarray(proba).argmax(axis=1)]

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        """x có đủ cột feature (thừa cột thì bỏ qua); trả về (n, 4) theo thứ tự CLASSES. NaN được LightGBM xử lý."""
        missing = [f for f in self.features if f not in x.columns]
        if missing:
            raise KeyError(f"thiếu feature: {missing}")
        raw = self.booster.predict(x[self.features].to_numpy(dtype=float), num_threads=1)
        out = np.zeros((len(x), len(CLASSES)))
        out[:, self.meta["class_index"]] = raw
        return out


# ---------------------------------------------------------------- model hai tầng (v2)

def logit_params(pipe) -> dict:
    """Tham số của pipeline SimpleImputer(median) -> StandardScaler -> LogisticRegression (sklearn), dạng JSON."""
    imp, sc, lr = pipe[0], pipe[1], pipe[-1]
    return {"median": imp.statistics_.tolist(), "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(),
            "coef": lr.coef_.tolist(), "intercept": lr.intercept_.tolist(), "classes": [int(c) for c in lr.classes_]}


def logit_predict(p: dict, x: np.ndarray, n_classes: int) -> np.ndarray:
    """Như pipe.predict_proba của sklearn (nhị phân: sigmoid; đa lớp: softmax), cột theo chỉ số lớp 0..n_classes-1."""
    x = np.where(np.isnan(x), np.asarray(p["median"]), x)
    z = (x - np.asarray(p["mean"])) / np.asarray(p["scale"])
    s = z @ np.asarray(p["coef"]).T + np.asarray(p["intercept"])
    if s.shape[1] == 1:
        p1 = 1 / (1 + np.exp(-s[:, 0]))
        raw = np.column_stack([1 - p1, p1])
    else:
        e = np.exp(s - s.max(axis=1, keepdims=True))
        raw = e / e.sum(axis=1, keepdims=True)
    out = np.zeros((len(x), n_classes))
    out[:, p["classes"]] = raw
    return out


@dataclass
class TwoStageModel:
    """P(high_vol) = tầng 1; P(bull, bear, sideways) = (1 - p_hv) * tầng 2 (logistic hoặc tỷ lệ lớp cố định)."""
    meta: dict
    params: dict

    model_id = RegimeModel.model_id
    horizon = RegimeModel.horizon
    features = RegimeModel.features
    track = RegimeModel.track

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        missing = [f for f in self.features if f not in x.columns]
        if missing:
            raise KeyError(f"thiếu feature: {missing}")
        s1, s2 = self.params["stage1"], self.params["stage2"]
        p_hv = logit_predict(s1, x[s1["features"]].to_numpy(dtype=float), 2)[:, 1]
        if s2["kind"] == "prior":
            q = np.tile(np.asarray(s2["prior"], dtype=float), (len(x), 1))
        else:
            q = logit_predict(s2, x[s2["features"]].to_numpy(dtype=float), len(s2["dir_classes"]))
        out = np.zeros((len(x), len(CLASSES)))
        for j, c in enumerate(s2["dir_classes"]):
            out[:, CLASSES.index(c)] = (1 - p_hv) * q[:, j]
        out[:, CLASSES.index("high_vol")] = p_hv
        return out

    def decide(self, proba: np.ndarray) -> list[str]:
        """argmax(p / π), π = tỷ lệ lớp trong train (theo thứ tự CLASSES)."""
        pi = np.asarray(self.params["decision_prior"], dtype=float)
        return [CLASSES[i] for i in (np.asarray(proba) / pi).argmax(axis=1)]


def save_two_stage(params: dict, meta: dict, model_dir: Path = MODEL_DIR) -> Path:
    """Không ghi đè, như save_model."""
    out = model_dir / meta["model_id"]
    if out.exists():
        raise FileExistsError(f"{out} đã có; đổi phiên bản model nếu muốn train lại")
    out.mkdir(parents=True)
    (out / "params.json").write_text(json.dumps(params, indent=1))
    meta = {**meta, "model_type": "two_stage_logit", "classes": CLASSES, "sha256": _sha256(out / "params.json")}
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str))
    return out


def load_model(path: Path) -> RegimeModel | TwoStageModel:
    meta = json.loads((path / "meta.json").read_text())
    if meta.get("model_type") == "two_stage_logit":
        if _sha256(path / "params.json") != meta["sha256"]:
            raise ValueError(f"{path}/params.json không khớp sha256 trong meta.json")
        params = json.loads((path / "params.json").read_text())
        used = params["stage1"]["features"] + params["stage2"].get("features", [])
        if sorted(set(used)) != sorted(meta["features"]):
            raise ValueError(f"{path}: danh sách feature trong meta.json khác params.json")
        return TwoStageModel(meta, params)
    if _sha256(path / "model.txt") != meta["sha256"]:
        raise ValueError(f"{path}/model.txt không khớp sha256 trong meta.json")
    booster = lgb.Booster(model_file=str(path / "model.txt"))
    if booster.feature_name() != meta["features"]:
        raise ValueError(f"{path}: thứ tự feature của booster khác meta.json")
    return RegimeModel(meta, booster)


def load_models(model_dir: Path = MODEL_DIR) -> dict[str, RegimeModel | TwoStageModel]:
    return {p.name: load_model(p) for p in sorted(model_dir.glob("*/")) if (p / "meta.json").exists()}


_CACHE: dict = {}


def cached_models(model_dir: Path = MODEL_DIR) -> dict[str, RegimeModel | TwoStageModel]:
    """load_models nạp một lần mỗi tiến trình (Python worker của Spark được dùng lại giữa các task)."""
    key = str(model_dir)
    if key not in _CACHE:
        _CACHE[key] = load_models(Path(model_dir))
    return _CACHE[key]


def latest_for(models: dict, horizon: int, track: str = "price"):
    """Model mới nhất (trained_at) của một horizon trong một nhánh (track): cùng quy tắc với
    serving.regime_api.pick_model khi không chỉ định model_id. Mặc định nhánh "price", nên thêm model "full" không làm
    đổi model chính."""
    cands = [m for m in models.values() if m.horizon == horizon and m.track == track]
    if not cands:
        raise KeyError(f"không có model cho H={horizon}, track={track}")
    return max(cands, key=lambda m: m.meta["trained_at"])
