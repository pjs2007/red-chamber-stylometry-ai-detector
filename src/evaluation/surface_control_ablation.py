"""表面特征剥离对照实验：在精确等长截断与全去标点条件下检验模型是否依赖长度或标点伪特征。"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from src.utils import load_config, read_jsonl, resolve_path

PUNCT_RE = re.compile(r"[，。！？；：、“”‘’（）《》—…·、,.!?;:\"'()\[\]\s]+")


def _transform_text(text: str, mode: str) -> str:
    if mode == "raw":
        return text
    if mode == "equal_350":
        return text[:350]
    if mode == "no_punct":
        return PUNCT_RE.sub("", text)
    if mode == "equal_298_no_punct":
        return PUNCT_RE.sub("", text)[:298]
    raise ValueError(f"Unknown ablation mode: {mode}")


def _compute_metrics(y_true: List[int], y_pred: List[int]) -> Dict[str, float]:
    yt, yp = np.array(y_true), np.array(y_pred)
    acc = float((yt == yp).mean())
    f1s = []
    for c in (0, 1, 2):
        tp = int(((yt == c) & (yp == c)).sum())
        fp = int(((yt != c) & (yp == c)).sum())
        fn = int(((yt == c) & (yp != c)).sum())
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1s.append(2 * prec * rec / max(prec + rec, 1e-12))
    ai_tp = int(((yt == 2) & (yp == 2)).sum())
    ai_prec = ai_tp / max(int((yp == 2).sum()), 1)
    ai_rec = ai_tp / max(int((yt == 2).sum()), 1)
    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "ai_precision": round(ai_prec, 4),
        "ai_recall": round(ai_rec, 4),
    }


def run_surface_control_ablation(
    config_path: str | Path | None = None,
    models: Tuple[str, ...] = ("textcnn", "macbert_large", "qwen25_7b_lora"),
) -> Dict[str, Any]:
    cfg = load_config(config_path)
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    ckpt_root = resolve_path(cfg["paths"]["checkpoints_dir"])
    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])

    test_rows = read_jsonl(proc_dir / "test.jsonl")
    modes = ["raw", "equal_350", "no_punct", "equal_298_no_punct"]
    no_punct_lens = [len(PUNCT_RE.sub("", r["text"])) for r in test_rows]
    min_no_punct = min(no_punct_lens)
    assert min_no_punct >= 298, f"Expected all cleaned no-punct test samples >= 298 chars, got {min_no_punct}"
    report: Dict[str, Any] = {
        "n_test": len(test_rows),
        "min_no_punct_chars": min_no_punct,
        "equal_no_punct_len": 298,
        "modes": modes,
        "models": {},
    }

    for mkey in models:
        predictor = None
        try:
            if mkey == "textcnn" and (ckpt_root / "textcnn" / "model.pt").exists():
                from src.models.textcnn import TextCNNPredictor
                predictor = TextCNNPredictor(ckpt_root / "textcnn")
            elif mkey == "macbert_large" and (ckpt_root / "macbert_large" / "model_v3.pt").exists():
                from src.models.train_macbert import MacBERTPredictor
                predictor = MacBERTPredictor(ckpt_root / "macbert_large")
            elif mkey == "qwen25_7b_lora" and (ckpt_root / "qwen25_7b_lora" / "adapter_model.safetensors").exists():
                from src.models.train_qwen_lora import QwenLoRAPredictor
                predictor = QwenLoRAPredictor(ckpt_root / "qwen25_7b_lora")
        except Exception as exc:
            report["models"][mkey] = {"skipped": f"{exc.__class__.__name__}: {exc}"}
            continue

        if predictor is None:
            report["models"][mkey] = {"skipped": "checkpoint_not_found"}
            continue

        res_by_mode: Dict[str, Any] = {}
        for mode in modes:
            yt, yp = [], []
            for r in test_rows:
                out = predictor.predict(_transform_text(r["text"], mode))
                yt.append(int(r["label"]))
                yp.append(int(out["pred"]))
            res_by_mode[mode] = _compute_metrics(yt, yp)
            print(
                f"[{mkey}] {mode:18s} | Acc={res_by_mode[mode]['accuracy']*100:.2f}% | "
                f"Macro-F1={res_by_mode[mode]['macro_f1']*100:.2f}% | "
                f"AI-P={res_by_mode[mode]['ai_precision']*100:.2f}% | AI-R={res_by_mode[mode]['ai_recall']*100:.2f}%"
            )
        report["models"][mkey] = res_by_mode

    out_path = metrics_dir / "surface_control_ablation.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"✅ 表面特征剥离对照实验结果已保存：{out_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="运行等长截断与全去标点表面特征对照实验")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--models", nargs="+", default=["textcnn", "macbert_large", "qwen25_7b_lora"])
    args = parser.parse_args()
    run_surface_control_ablation(config_path=args.config, models=tuple(args.models))


if __name__ == "__main__":
    main()
