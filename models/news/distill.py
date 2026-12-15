"""Distill nhãn silver (Qwen2.5-7B) sang PhoBERT: một encoder, hai head (event 16 lớp, sentiment 3 lớp).

- Dữ liệu và cách chia: models/news/data.py (train < 08/2024, val 08/2024–01/2025, silver_test từ 02/2025).
- Train: AdamW, warmup tuyến tính, bf16 autocast, trọng số lớp = (n_max / n_c)^0.5. Mỗi epoch xen kẽ batch event
  và batch sentiment theo tỷ lệ số mẫu. Chọn epoch có điểm val cao nhất (trung bình macro-F1 event 16 lớp và
  macro-F1 sentiment).
- Chấm (độ khớp với LLM, không phải độ đúng thật; độ đúng thật chấm trên gold):
  event macro-F1 15 loại không tính none, F1 cấp nhóm A/B/C/none, sentiment macro-F1 3 lớp.
- Lưu: <NEWS_MODEL_DIR>/<model_id>/ gồm model.pt (state dict), tokenizer/, meta.json, metrics.json; không ghi đè.
  Ghi thêm một dòng vào eval/news_runs.csv.

Chạy:
    .venv/bin/python -m models.news.distill --model-id news-v1                 # khoảng 10 phút trên RTX 4050
    .venv/bin/python -m models.news.distill --model-id smoke --smoke          # vài bước trên CPU để thử code
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch import nn
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from eval.splits import SEED
from ingest.config import DATA_DIR, _path
from models.news.data import SENT_CLASSES, SILVER_PATH, build_examples, event_classes, event_groups, load_silver

BASE_MODEL = "vinai/phobert-base-v2"
MAX_LEN = 160                        # tiêu đề + sapo sau tách từ: trung vị 43 từ, dài nhất khoảng 140
MODEL_DIR = _path("NEWS_MODEL_DIR", str(DATA_DIR / "models" / "news"))
RUNS_CSV = Path(__file__).resolve().parents[2] / "eval" / "news_runs.csv"


class NewsModel(nn.Module):
    def __init__(self, base: str = BASE_MODEL, n_event: int = 16, n_sent: int = 3, dropout: float = 0.1):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(base)
        h = self.encoder.config.hidden_size
        self.drop = nn.Dropout(dropout)
        self.event_head = nn.Linear(h, n_event)
        self.sent_head = nn.Linear(h, n_sent)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cls = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        cls = self.drop(cls)
        return self.event_head(cls), self.sent_head(cls)


def encode(tok, texts: list[str], pair: list[str] | None = None) -> dict:
    if pair is None:
        return tok(texts, truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt")
    return tok(pair, texts, truncation="only_second", max_length=MAX_LEN, padding=True, return_tensors="pt")


def class_weights(labels: pd.Series, classes: list[str]) -> torch.Tensor:
    n = labels.value_counts().reindex(classes).fillna(0).to_numpy(dtype=float)
    w = np.sqrt(n.max() / np.maximum(n, 1))
    return torch.tensor(w / w.mean(), dtype=torch.float32)


def batches(df: pd.DataFrame, size: int, rng: np.random.Generator | None) -> list[pd.DataFrame]:
    idx = np.arange(len(df)) if rng is None else rng.permutation(len(df))
    return [df.iloc[idx[i:i + size]] for i in range(0, len(df), size)]


@torch.no_grad()
def predict(model: NewsModel, tok, df: pd.DataFrame, task: str, device: str, size: int = 128) -> np.ndarray:
    model.eval()
    out = []
    for b in batches(df, size, None):
        enc = encode(tok, b["text"].tolist(), b["target_text"].tolist() if task == "sent" else None).to(device)
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
            ev, se = model(enc["input_ids"], enc["attention_mask"])
        out.append(torch.softmax((ev if task == "event" else se).float(), -1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 16 if task == "event" else 3))


def event_metrics(y: list[str], pred: list[str]) -> dict:
    classes = event_classes()
    types = [c for c in classes if c != "none"]
    grp = event_groups()
    yg, pg = [grp[c] for c in y], [grp[c] for c in pred]
    groups = sorted(set(grp.values()))
    out = {"event_macro_f1_types": f1_score(y, pred, labels=types, average="macro", zero_division=0),
           "event_macro_f1_all": f1_score(y, pred, labels=classes, average="macro", zero_division=0),
           "event_macro_f1_groups": f1_score(yg, pg, labels=groups, average="macro", zero_division=0),
           "event_acc": float(np.mean(np.array(y) == np.array(pred)))}
    out |= {f"f1_group_{g}": f1_score(yg, pg, labels=[g], average="macro", zero_division=0) for g in groups}
    out |= {f"f1_{c}": f1_score(y, pred, labels=[c], average="macro", zero_division=0) for c in classes}
    return out


def sent_metrics(y: list[str], pred: list[str]) -> dict:
    out = {"sent_macro_f1": f1_score(y, pred, labels=SENT_CLASSES, average="macro", zero_division=0)}
    out |= {f"f1_sent_{c}": f1_score(y, pred, labels=[c], average="macro", zero_division=0) for c in SENT_CLASSES}
    return out


def evaluate(model, tok, ev: pd.DataFrame, se: pd.DataFrame, device: str) -> dict:
    classes = event_classes()
    pe = predict(model, tok, ev, "event", device).argmax(1)
    ps = predict(model, tok, se, "sent", device).argmax(1)
    m = event_metrics(ev["label"].tolist(), [classes[i] for i in pe])
    m |= sent_metrics(se["label"].tolist(), [SENT_CLASSES[i] for i in ps])
    m["score"] = (m["event_macro_f1_all"] + m["sent_macro_f1"]) / 2
    m["n_event"], m["n_sent"] = len(ev), len(se)
    return m


def git(*a: str) -> str:
    return subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()


def train(model_id: str, epochs: int, lr: float, batch: int, smoke: bool) -> Path:
    out_dir = MODEL_DIR / model_id
    if out_dir.exists() and not smoke:
        raise SystemExit(f"{out_dir} đã có; đổi --model-id để train lại")
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    device = "cuda" if torch.cuda.is_available() and not smoke else "cpu"
    classes = event_classes()

    t0 = time.time()
    silver = load_silver()
    ev, se = build_examples(silver)
    if smoke:
        ev = ev.groupby("split").head(48)
        se = se.groupby("split").head(32)
        epochs = 1
    tr_ev, tr_se = ev[ev.split == "train"], se[se.split == "train"]
    print(f"dữ liệu {time.time() - t0:.0f}s: event {ev.split.value_counts().to_dict()}, sentiment {se.split.value_counts().to_dict()}")

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = NewsModel(n_event=len(classes), n_sent=len(SENT_CLASSES)).to(device)
    loss_ev = nn.CrossEntropyLoss(weight=class_weights(tr_ev["label"], classes).to(device))
    loss_se = nn.CrossEntropyLoss(weight=class_weights(tr_se["label"], SENT_CLASSES).to(device))
    ev_idx = {c: i for i, c in enumerate(classes)}
    se_idx = {c: i for i, c in enumerate(SENT_CLASSES)}

    steps_per_epoch = math.ceil(len(tr_ev) / batch) + math.ceil(len(tr_se) / batch)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps_per_epoch * epochs), steps_per_epoch * epochs)

    best, best_state, history = -1.0, None, []
    for epoch in range(1, epochs + 1):
        model.train()
        jobs = [("event", b) for b in batches(tr_ev, batch, rng)] + [("sent", b) for b in batches(tr_se, batch, rng)]
        jobs = [jobs[i] for i in rng.permutation(len(jobs))]
        t1, total = time.time(), 0.0
        for step, (task, b) in enumerate(jobs, 1):
            enc = encode(tok, b["text"].tolist(), b["target_text"].tolist() if task == "sent" else None).to(device)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
                ev_logits, se_logits = model(enc["input_ids"], enc["attention_mask"])
            if task == "event":
                y = torch.tensor([ev_idx[c] for c in b["label"]], device=device)
                loss = loss_ev(ev_logits.float(), y)
            else:
                y = torch.tensor([se_idx[c] for c in b["label"]], device=device)
                loss = loss_se(se_logits.float(), y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item()
            if step % 50 == 0:
                print(f"  epoch {epoch} bước {step}/{len(jobs)}, loss {total / step:.4f}, {time.time() - t1:.0f}s", flush=True)
        val = evaluate(model, tok, ev[ev.split == "val"], se[se.split == "val"], device)
        history.append({"epoch": epoch, "loss": total / len(jobs), **{k: val[k] for k in
                        ("score", "event_macro_f1_all", "event_macro_f1_groups", "sent_macro_f1")}})
        print(f"epoch {epoch}: loss {total / len(jobs):.4f}, {time.time() - t1:.0f}s; val score {val['score']:.4f} "
              f"(event 16 lớp {val['event_macro_f1_all']:.4f}, nhóm {val['event_macro_f1_groups']:.4f}, "
              f"sentiment {val['sent_macro_f1']:.4f})", flush=True)
        if val["score"] > best:
            best, best_epoch = val["score"], epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    metrics = {split: evaluate(model, tok, ev[ev.split == split], se[se.split == split], device)
               for split in ("val", "silver_test")}

    if smoke:                                           # thử code: không lưu gì
        print({s: round(m["score"], 4) for s, m in metrics.items()})
        return out_dir
    out_dir.mkdir(parents=True)
    torch.save(best_state, out_dir / "model.pt")
    tok.save_pretrained(out_dir / "tokenizer")
    meta = {"model_id": model_id, "base_model": BASE_MODEL, "max_len": MAX_LEN, "event_classes": classes,
            "sent_classes": SENT_CLASSES, "segmenter": "pyvi.ViTokenizer", "input": "title . sapo (NFC, tách từ)",
            "sent_input": "(target_text, text)", "silver": SILVER_PATH.name,
            "split": {"val_start": str(pd.Timestamp(silver.published_date[silver.split == 'val'].min()).date()),
                      "silver_test_start": str(pd.Timestamp(silver.published_date[silver.split == 'silver_test'].min()).date())},
            "epochs": epochs, "best_epoch": best_epoch, "lr": lr, "batch": batch, "seed": SEED, "smoke": smoke,
            "history": history, "git_commit": git("rev-parse", "--short", "HEAD"),
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    rows = [{"run_at": meta["trained_at"], "git_commit": meta["git_commit"], "model_id": model_id, "eval_set": s,
             **{k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()}} for s, m in metrics.items()]
    pd.DataFrame(rows).to_csv(RUNS_CSV, mode="a", header=not RUNS_CSV.exists(), index=False)
    for s, m in metrics.items():
        print(f"{s}: event 15 loại {m['event_macro_f1_types']:.4f}, 16 lớp {m['event_macro_f1_all']:.4f}, "
              f"nhóm {m['event_macro_f1_groups']:.4f}, sentiment {m['sent_macro_f1']:.4f}")
    print(f"→ {out_dir}  (epoch tốt nhất {best_epoch}, tổng {time.time() - t0:.0f}s)")
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--smoke", action="store_true", help="vài chục mẫu, 1 epoch, CPU: chỉ để thử code")
    a = ap.parse_args()
    train(a.model_id, a.epochs, a.lr, a.batch, a.smoke)


if __name__ == "__main__":
    main()
