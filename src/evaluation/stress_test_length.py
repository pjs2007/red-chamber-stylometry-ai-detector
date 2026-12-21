"""方案 2 压力测试：短文本截断鲁棒性实验（100 / 200 / 300 / 450 字）。

评估当输入文本大幅缩短至仅 1–2 句话（100–200 字）时，TextCNN、MacBERT-Large、
Qwen2.5-7B-LoRA 及三模型软融合集成的 Macro-F1 与准确率衰减曲线，自动输出图表 9。
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

from src.evaluation.evaluate_and_plot import ENSEMBLE_WEIGHTS, MODEL_ORDER_WITH_ENSEMBLE
from src.models.textcnn import CharVocab, TextCNN, predict_records as predict_textcnn
from src.models.train_macbert import MacBERTPredictor, predict_hf_records
from src.models.train_qwen_lora import QwenLoRAPredictor, predict_qwen_records
from src.utils import load_config, read_jsonl, resolve_path, setup_chinese_matplotlib


LENGTH_LEVELS = [100, 200, 300, 500]


def _truncate_records(records: List[Dict[str, Any]], max_chars: int) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for r in records:
        item = dict(r)
        txt = r["text"][:max_chars]
        item["text"] = txt
        item["char_len"] = len(txt)
        out.append(item)
    return out


def _plot_stress_test(results: Dict[str, Any], out_path: Path) -> None:
    setup_chinese_matplotlib()
    lengths = results["lengths"]
    markers = {"textcnn": "s", "macbert_large": "o", "qwen25_7b_lora": "D", "ensemble_3models": "^"}
    # 针对紧邻数值点错开标注位置，彻底杜绝任何文字重叠
    label_offsets = {
        "ensemble_3models": {100: (0, -14), 200: (0, -14), 300: (0, -14), 500: (18, 9)},
        "macbert_large": {100: (0, 10), 200: (0, 10), 300: (0, 10), 500: (-24, 9)},
        "qwen25_7b_lora": {100: (0, 10), 200: (0, 10), 300: (0, 10), 500: (22, -6)},
        "textcnn": {100: (0, -14), 200: (0, -14), 300: (0, 10), 500: (0, -14)},
    }

    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.2))
    for ax, metric_key, title, ylabel in [
        (axes[0], "macro_f1", "不同文本长度下多模型 Macro-F1 鲁棒性曲线", "Macro-F1 (%)"),
        (axes[1], "accuracy", "不同文本长度下多模型准确率 (Accuracy) 鲁棒性曲线", "Accuracy (%)"),
    ]:
        for mkey, name, color in MODEL_ORDER_WITH_ENSEMBLE:
            if mkey not in results["models"]:
                continue
            vals = [results["models"][mkey][str(L)][metric_key] * 100.0 for L in lengths]
            ls = "--" if mkey == "ensemble_3models" else "-"
            lw = 2.8 if mkey in ("macbert_large", "ensemble_3models") else 2.2
            ax.plot(lengths, vals, marker=markers[mkey], markersize=7.5, linestyle=ls, linewidth=lw, color=color, label=name)
            for lx, vy in zip(lengths, vals):
                dx, dy = label_offsets.get(mkey, {}).get(lx, (0, 9))
                ax.annotate(
                    f"{vy:.1f}%",
                    (lx, vy),
                    textcoords="offset points",
                    xytext=(dx, dy),
                    ha="center",
                    va="center",
                    fontsize=8.3,
                    color=color,
                    fontweight="bold",
                )

        ax.set_xticks(lengths)
        ax.set_xticklabels([f"{L}字" if L < 500 else "完整段落\n(350–500字)" for L in lengths], fontsize=10)
        ax.set_xlim(70, 555)
        ax.set_xlabel("输入文本长度限制（截断压力测试）", fontsize=10.5)
        ax.set_ylabel(ylabel, fontsize=10.5)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_ylim(50, 104)
        ax.legend(loc="lower right", frameon=True, fontsize=9.0)
        ax.grid(alpha=0.28, linestyle=":")

    plt.suptitle("短文本极限压力测试：验证多尺度模型在短句段下的风格泛化韧性", fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"📊 已生成短文本压力测试图：{out_path}")


def run_length_stress_test(config_path: str | Path | None = None) -> Dict[str, Any]:
    cfg = load_config(config_path)
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    ckpt_root = resolve_path(cfg["paths"]["checkpoints_dir"])
    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
    fig_dir = resolve_path(cfg["paths"]["figures_dir"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    test_recs = read_jsonl(proc_dir / "test.jsonl")
    trunc_sets = {L: _truncate_records(test_recs, L) for L in LENGTH_LEVELS}

    probs_store: Dict[str, Dict[int, List[Dict[str, Any]]]] = {}
    results: Dict[str, Any] = {"lengths": LENGTH_LEVELS, "n_test": len(test_recs), "models": {}}

    # 1. TextCNN
    t_dir = ckpt_root / "textcnn"
    if (t_dir / "model.pt").exists():
        print("🧪 [压力测试 1/3] 评估 TextCNN 不同文本长度鲁棒性...")
        meta = json.loads((t_dir / "meta.json").read_text(encoding="utf-8"))
        vocab = CharVocab.load(t_dir / "vocab.json")
        model = TextCNN(
            vocab_size=meta["vocab_size"],
            embed_dim=meta["embed_dim"],
            num_filters=meta["num_filters"],
            kernel_sizes=meta["kernel_sizes"],
            num_classes=3,
            dropout=meta["dropout"],
            pad_idx=vocab.pad_id,
        ).to(device)
        model.load_state_dict(torch.load(t_dir / "model.pt", map_location=device, weights_only=True))
        probs_store["textcnn"] = {}
        results["models"]["textcnn"] = {}
        for L in LENGTH_LEVELS:
            preds, _ = predict_textcnn(model, trunc_sets[L], vocab, int(meta["max_len"]), 64, device)
            probs_store["textcnn"][L] = preds
            y_t = [p["label"] for p in preds]
            y_p = [p["pred"] for p in preds]
            results["models"]["textcnn"][str(L)] = {
                "accuracy": round(float(accuracy_score(y_t, y_p)), 4),
                "macro_f1": round(float(f1_score(y_t, y_p, average="macro")), 4),
            }
        del model

    # 2. MacBERT-Large
    m_dir = ckpt_root / "macbert_large"
    if (m_dir / "meta.json").exists():
        print("🧪 [压力测试 2/3] 评估 MacBERT-Large 不同文本长度鲁棒性...")
        mp = MacBERTPredictor(m_dir)
        probs_store["macbert_large"] = {}
        results["models"]["macbert_large"] = {}
        for L in LENGTH_LEVELS:
            preds, _ = predict_hf_records(mp.model, mp.tokenizer, trunc_sets[L], mp.max_len, 32, mp.device, mp.use_bf16)
            probs_store["macbert_large"][L] = preds
            y_t = [p["label"] for p in preds]
            y_p = [p["pred"] for p in preds]
            results["models"]["macbert_large"][str(L)] = {
                "accuracy": round(float(accuracy_score(y_t, y_p)), 4),
                "macro_f1": round(float(f1_score(y_t, y_p, average="macro")), 4),
            }
        del mp
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 3. Qwen2.5-7B-LoRA
    q_dir = ckpt_root / "qwen25_7b_lora"
    if (q_dir / "meta.json").exists():
        print("🧪 [压力测试 3/3] 评估 Qwen2.5-7B-LoRA 不同文本长度鲁棒性...")
        qp = QwenLoRAPredictor(q_dir)
        probs_store["qwen25_7b_lora"] = {}
        results["models"]["qwen25_7b_lora"] = {}
        for L in LENGTH_LEVELS:
            preds, _ = predict_qwen_records(qp.model, qp.tokenizer, trunc_sets[L], qp.max_len, 16, qp.device)
            probs_store["qwen25_7b_lora"][L] = preds
            y_t = [p["label"] for p in preds]
            y_p = [p["pred"] for p in preds]
            results["models"]["qwen25_7b_lora"][str(L)] = {
                "accuracy": round(float(accuracy_score(y_t, y_p)), 4),
                "macro_f1": round(float(f1_score(y_t, y_p, average="macro")), 4),
            }
        del qp
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 4. 三模型软加权集成
    if all(k in probs_store for k in ENSEMBLE_WEIGHTS):
        results["models"]["ensemble_3models"] = {}
        for L in LENGTH_LEVELS:
            y_t, y_p = [], []
            n = len(trunc_sets[L])
            for idx in range(n):
                p_vec = sum(
                    w * np.array(probs_store[k][L][idx]["probs"], dtype=np.float64)
                    for k, w in ENSEMBLE_WEIGHTS.items()
                )
                y_t.append(probs_store["qwen25_7b_lora"][L][idx]["label"])
                y_p.append(int(np.argmax(p_vec)))
            results["models"]["ensemble_3models"][str(L)] = {
                "accuracy": round(float(accuracy_score(y_t, y_p)), 4),
                "macro_f1": round(float(f1_score(y_t, y_p, average="macro")), 4),
            }

    out_json = metrics_dir / "length_stress_test.json"
    out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    _plot_stress_test(results, fig_dir / "09_short_text_robustness.png")

    print("✅ 短文本极限压力测试完成！各长度 Macro-F1 摘要：")
    for mkey, name, _ in MODEL_ORDER_WITH_ENSEMBLE:
        if mkey in results["models"]:
            row = " | ".join(f"{L}字: {results['models'][mkey][str(L)]['macro_f1']*100:.2f}%" for L in LENGTH_LEVELS)
            print(f"   {name:22s}: {row}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="运行短文本截断压力测试（100/200/300/450字）")
    parser.add_argument("--config", type=str, default=None, help="配置文件路径")
    args = parser.parse_args()
    run_length_stress_test(config_path=args.config)


if __name__ == "__main__":
    main()
