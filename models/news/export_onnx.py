"""Xuất model tin (models/news/distill.py) sang ONNX để chạy embedded trong Spark (CPU, onnxruntime).

- model.onnx: fp32, đầu vào input_ids/attention_mask (batch, độ dài thay đổi), đầu ra event_logits, sent_logits.
- model.int8.onnx: lượng tử hóa động int8 (nhanh hơn trên CPU); kiểm tra độ khớp nhãn với bản fp32.
- Kiểm tra: so logits ONNX fp32 với PyTorch fp32 trên một mẫu bài val; lệch lớn thì dừng.
Ghi kết quả kiểm tra vào onnx_check.json trong thư mục model.

Chạy: .venv/bin/python -m models.news.export_onnx --model-id news-v1
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from models.news.data import build_examples, load_silver
from models.news.distill import MODEL_DIR, NewsModel, encode

OPSET = 17
MAX_ABS_DIFF = 1e-3


def load_torch(model_dir) -> tuple[NewsModel, object, dict]:
    from transformers import AutoTokenizer
    meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
    model = NewsModel(base=meta["base_model"], n_event=len(meta["event_classes"]), n_sent=len(meta["sent_classes"]))
    model.load_state_dict(torch.load(model_dir / "model.pt", map_location="cpu"))
    model.eval()
    return model, AutoTokenizer.from_pretrained(model_dir / "tokenizer"), meta


def export(model_id: str, n_check: int = 256) -> None:
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic

    model_dir = MODEL_DIR / model_id
    model, tok, meta = load_torch(model_dir)
    ev, se = build_examples(load_silver())
    ev_val = ev[ev.split == "val"].head(n_check)
    se_val = se[se.split == "val"].head(n_check)

    dummy = encode(tok, ev_val["text"].head(2).tolist())
    onnx_path = model_dir / "model.onnx"
    torch.onnx.export(model, (dummy["input_ids"], dummy["attention_mask"]), onnx_path, opset_version=OPSET,
                      input_names=["input_ids", "attention_mask"], output_names=["event_logits", "sent_logits"],
                      dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"},
                                    "event_logits": {0: "batch"}, "sent_logits": {0: "batch"}}, dynamo=False)
    int8_path = model_dir / "model.int8.onnx"
    quantize_dynamic(str(onnx_path), str(int8_path), weight_type=QuantType.QInt8)

    def run_torch(enc):
        with torch.no_grad():
            return [x.numpy() for x in model(enc["input_ids"], enc["attention_mask"])]

    def run_ort(sess, enc):
        return sess.run(None, {"input_ids": enc["input_ids"].numpy(), "attention_mask": enc["attention_mask"].numpy()})

    check = {"opset": OPSET}
    for name, path in (("fp32", onnx_path), ("int8", int8_path)):
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        diffs, agree_ev, agree_se, n_ev, n_se, t_ort = [], 0, 0, 0, 0, 0.0
        for task, df in (("event", ev_val), ("sent", se_val)):
            for i in range(0, len(df), 32):
                b = df.iloc[i:i + 32]
                enc = encode(tok, b["text"].tolist(), b["target_text"].tolist() if task == "sent" else None)
                k = 0 if task == "event" else 1
                ref = run_torch(enc)[k]
                t = time.perf_counter()
                out = run_ort(sess, enc)[k]
                t_ort += time.perf_counter() - t
                diffs.append(float(np.abs(out - ref).max()))
                same = int((out.argmax(1) == ref.argmax(1)).sum())
                if task == "event":
                    agree_ev, n_ev = agree_ev + same, n_ev + len(b)
                else:
                    agree_se, n_se = agree_se + same, n_se + len(b)
        check[name] = {"max_abs_diff": max(diffs), "event_label_agree": agree_ev / n_ev, "sent_label_agree": agree_se / n_se,
                       "ms_per_example": 1000 * t_ort / (n_ev + n_se), "size_mb": path.stat().st_size / 2**20}
        print(name, check[name])
    if check["fp32"]["max_abs_diff"] > MAX_ABS_DIFF:
        raise SystemExit(f"ONNX fp32 lệch PyTorch {check['fp32']['max_abs_diff']:.2e} > {MAX_ABS_DIFF}")
    (model_dir / "onnx_check.json").write_text(json.dumps(check, indent=2), encoding="utf-8")
    print(f"→ {onnx_path}, {int8_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model-id", required=True)
    a = ap.parse_args()
    export(a.model_id)


if __name__ == "__main__":
    main()
