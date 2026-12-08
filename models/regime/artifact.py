"""Lưu và nạp model regime đã train, kèm metadata. Dùng chung cho FastAPI (served) và Spark (embedded).

Mỗi model là một thư mục <MODEL_DIR>/<model_id>/ gồm:
- model.txt : LightGBM Booster dạng text
- meta.json : model_id, horizon, label_version, danh sách feature (đúng thứ tự), lớp, khoảng train, tham số,
              git commit lúc train, sha256 của model.txt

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

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        """x có đủ cột feature (thừa cột thì bỏ qua); trả về (n, 4) theo thứ tự CLASSES. NaN được LightGBM xử lý."""
        missing = [f for f in self.features if f not in x.columns]
        if missing:
            raise KeyError(f"thiếu feature: {missing}")
        raw = self.booster.predict(x[self.features].to_numpy(dtype=float), num_threads=1)
        out = np.zeros((len(x), len(CLASSES)))
        out[:, self.meta["class_index"]] = raw
        return out


def load_model(path: Path) -> RegimeModel:
    meta = json.loads((path / "meta.json").read_text())
    if _sha256(path / "model.txt") != meta["sha256"]:
        raise ValueError(f"{path}/model.txt không khớp sha256 trong meta.json")
    booster = lgb.Booster(model_file=str(path / "model.txt"))
    if booster.feature_name() != meta["features"]:
        raise ValueError(f"{path}: thứ tự feature của booster khác meta.json")
    return RegimeModel(meta, booster)


def load_models(model_dir: Path = MODEL_DIR) -> dict[str, RegimeModel]:
    return {p.name: load_model(p) for p in sorted(model_dir.glob("*/")) if (p / "meta.json").exists()}
