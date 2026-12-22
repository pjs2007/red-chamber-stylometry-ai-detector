"""一键全量评估与论文级可视化引擎。

读取三组模型（TextCNN / MacBERT-Large / Qwen2.5-7B-LoRA）的盲测、消融与 OOD 预测文件，
自动计算全部核心指标、Mann-Whitney U 断层显著性检验，输出 6–7 张高清中文图表，
并生成可直接填入课程报告与 PPT 的 Markdown 实验结果汇总文档。
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

from src.utils import load_config, read_jsonl, resolve_path, setup_chinese_matplotlib


MODEL_ORDER = [
    ("textcnn", "TextCNN (~3M)", "#4C78A8"),
    ("macbert_large", "MacBERT-Large (325M)", "#F58518"),
    ("qwen25_7b_lora", "Qwen2.5-7B-LoRA (7.6B)", "#54A24B"),
]
MODEL_ORDER_WITH_ENSEMBLE = MODEL_ORDER + [
    ("ensemble_3models", "三模型软融合集成", "#7B5EA7"),
]
ENSEMBLE_WEIGHTS = {"textcnn": 0.15, "macbert_large": 0.35, "qwen25_7b_lora": 0.50}
CLASS_COLORS = {0: "#2E6F9E", 1: "#D96B43", 2: "#3B9A6E"}


def _build_ensemble_payload(raw_payloads: Dict[str, Dict[str, Any]]) -> Dict[str, Any] | None:
    """当三组模型预测文件齐全时，按与线上 FastAPI 一致的权重 (0.15/0.35/0.50) 构造软加权集成预测。"""
    if not all(k in raw_payloads for k in ENSEMBLE_WEIGHTS):
        return None

    def _fuse_list(field: str) -> List[Dict[str, Any]]:
        base_list = raw_payloads["qwen25_7b_lora"].get(field, [])
        if not base_list:
            return []
        by_id = {
            k: {r["id"]: r for r in raw_payloads[k].get(field, [])}
            for k in ENSEMBLE_WEIGHTS
        }
        fused: List[Dict[str, Any]] = []
        for item in base_list:
            rid = item["id"]
            probs = np.zeros(3, dtype=np.float64)
            w_sum = 0.0
            for k, w in ENSEMBLE_WEIGHTS.items():
                if rid in by_id[k]:
                    probs += w * np.array(by_id[k][rid]["probs"], dtype=np.float64)
                    w_sum += w
            if w_sum > 0:
                probs /= w_sum
            rec = dict(item)
            rec["pred"] = int(np.argmax(probs))
            rec["probs"] = [round(float(v), 6) for v in probs]
            fused.append(rec)
        return fused

    return {
        "model_key": "ensemble_3models",
        "display_name": "三模型软融合集成",
        "param_count": sum(int(raw_payloads[k].get("param_count", 0)) for k in ENSEMBLE_WEIGHTS),
        "train_seconds": sum(float(raw_payloads[k].get("train_seconds", 0.0)) for k in ENSEMBLE_WEIGHTS),
        "avg_infer_ms": round(sum(float(raw_payloads[k].get("avg_infer_ms", 0.0)) for k in ENSEMBLE_WEIGHTS), 2),
        "test_preds": _fuse_list("test_preds"),
        "test_masked_preds": _fuse_list("test_masked_preds"),
        "ood_preds": _fuse_list("ood_preds"),
    }


def _compute_cls_metrics(preds: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not preds:
        return {}
    y_true = np.array([int(p["label"]) for p in preds])
    y_pred = np.array([int(p["pred"]) for p in preds])
    y_prob = np.array([p["probs"] for p in preds], dtype=np.float64)

    acc = float(accuracy_score(y_true, y_pred))
    p_cls, r_cls, f1_cls, supp = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2], zero_division=0
    )
    macro_p = float(np.mean(p_cls))
    macro_r = float(np.mean(r_cls))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    y_bin = label_binarize(y_true, classes=[0, 1, 2])
    per_class_auc: Dict[int, float] = {}
    for c in range(3):
        if len(np.unique(y_bin[:, c])) == 2:
            per_class_auc[c] = float(roc_auc_score(y_bin[:, c], y_prob[:, c]))
        else:
            per_class_auc[c] = float("nan")

    valid_aucs = [v for v in per_class_auc.values() if not np.isnan(v)]
    macro_auc = float(np.mean(valid_aucs)) if valid_aucs else 0.0
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])

    return {
        "n": int(len(preds)),
        "accuracy": round(acc, 4),
        "macro_precision": round(macro_p, 4),
        "macro_recall": round(macro_r, 4),
        "macro_f1": round(macro_f1, 4),
        "macro_auc": round(macro_auc, 4),
        "per_class": {
            str(c): {
                "precision": round(float(p_cls[c]), 4),
                "recall": round(float(r_cls[c]), 4),
                "f1": round(float(f1_cls[c]), 4),
                "auc": round(per_class_auc[c], 4) if not np.isnan(per_class_auc[c]) else None,
                "support": int(supp[c]),
            }
            for c in range(3)
        },
        "confusion_matrix": cm.tolist(),
    }


def _compute_critical_zone_stats(preds: List[Dict[str, Any]], critical_chapters: List[int]) -> Dict[str, Any]:
    """计算临界区（默认第 76–85 回）条件续书倾向 S = P1/(P0+P1) 及 Mann-Whitney U 检验。"""
    crit_set = set(critical_chapters)
    by_ch: Dict[int, List[float]] = defaultdict(list)
    front_scores: List[float] = []
    back_scores: List[float] = []

    for p in preds:
        ch = int(p["chapter"])
        lbl = int(p["label"])
        if ch in crit_set and lbl in (0, 1):
            p0, p1 = float(p["probs"][0]), float(p["probs"][1])
            s = p1 / (p0 + p1 + 1e-12)
            by_ch[ch].append(s)
            if ch <= 80:
                front_scores.append(s)
            else:
                back_scores.append(s)

    per_chapter: Dict[str, Dict[str, float]] = {}
    for ch in sorted(critical_chapters):
        vals = by_ch.get(ch, [])
        if vals:
            arr = np.array(vals, dtype=np.float64)
            per_chapter[str(ch)] = {
                "n": int(len(vals)),
                "mean": round(float(arr.mean()), 4),
                "std": round(float(arr.std(ddof=1)) if len(vals) > 1 else 0.0, 4),
                "se": round(float(arr.std(ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0, 4),
            }

    front_ch_means = [per_chapter[str(ch)]["mean"] for ch in sorted(critical_chapters) if ch <= 80 and str(ch) in per_chapter]
    back_ch_means = [per_chapter[str(ch)]["mean"] for ch in sorted(critical_chapters) if ch > 80 and str(ch) in per_chapter]

    chapter_level_test: Dict[str, Any] = {}
    if len(front_ch_means) >= 2 and len(back_ch_means) >= 2:
        fc_arr, bc_arr = np.array(front_ch_means, dtype=np.float64), np.array(back_ch_means, dtype=np.float64)
        u_ch, p_ch = stats.mannwhitneyu(bc_arr, fc_arr, alternative="greater", method="exact")
        t_ch, tp_ch = stats.ttest_ind(bc_arr, fc_arr, equal_var=False, alternative="greater")
        pooled_ch = np.sqrt(((fc_arr.var(ddof=1) + bc_arr.var(ddof=1)) / 2.0) + 1e-12)
        d_ch = float((bc_arr.mean() - fc_arr.mean()) / pooled_ch)
        chapter_level_test = {
            "granularity": "chapter_independent_primary",
            "n_front_chapters": int(len(fc_arr)),
            "n_back_chapters": int(len(bc_arr)),
            "front_chapters_mean": round(float(fc_arr.mean()), 4),
            "back_chapters_mean": round(float(bc_arr.mean()), 4),
            "delta_jump": round(float(bc_arr.mean() - fc_arr.mean()), 4),
            "mann_whitney_u": round(float(u_ch), 2),
            "mann_whitney_p": float(p_ch),
            "welch_t": round(float(t_ch), 4),
            "welch_p": float(tp_ch),
            "cohen_d": round(d_ch, 3),
            "significant_001": bool(p_ch < 0.01),
        }

    if len(front_scores) >= 2 and len(back_scores) >= 2:
        u_stat, p_val = stats.mannwhitneyu(back_scores, front_scores, alternative="greater")
        t_stat, t_pval = stats.ttest_ind(back_scores, front_scores, equal_var=False, alternative="greater")
        f_arr, b_arr = np.array(front_scores), np.array(back_scores)
        pooled_sd = np.sqrt(((f_arr.var(ddof=1) + b_arr.var(ddof=1)) / 2.0) + 1e-12)
        cohen_d = float((b_arr.mean() - f_arr.mean()) / pooled_sd)
        test_res = {
            "granularity": "paragraph_exploratory",
            "note": "段落级检验存在回内相关性（伪重复），严谨独立假设检验请以 chapter_level_test 为主",
            "n_front_chunks": int(len(f_arr)),
            "n_back_chunks": int(len(b_arr)),
            "front_chapters_mean": round(float(f_arr.mean()), 4),
            "back_chapters_mean": round(float(b_arr.mean()), 4),
            "delta_jump": round(float(b_arr.mean() - f_arr.mean()), 4),
            "mann_whitney_u": round(float(u_stat), 2),
            "mann_whitney_p": float(p_val),
            "welch_t": round(float(t_stat), 4),
            "welch_p": float(t_pval),
            "cohen_d": round(cohen_d, 3),
            "significant_001": bool(p_val < 0.01),
        }
    else:
        test_res = {}

    return {
        "per_chapter": per_chapter,
        "chapter_level_test": chapter_level_test,
        "hypothesis_test": test_res,
    }


def _plot_metrics_comparison(summary: Dict[str, Any], out_path: Path) -> None:
    """图表 2：三组跨量级模型与软融合集成核心性能及推理速度对比图。"""
    active = [(k, name, color) for k, name, color in MODEL_ORDER_WITH_ENSEMBLE if k in summary["models"]]
    metrics_keys = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "macro_auc"]
    metrics_labels = ["Accuracy\n(准确率)", "Macro-P\n(宏精确率)", "Macro-R\n(宏召回率)", "Macro-F1", "Macro-AUC"]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4), gridspec_kw={"width_ratios": [2.3, 1.05]})

    ax = axes[0]
    x = np.arange(len(metrics_keys))
    width = 0.20 if len(active) >= 4 else (0.25 if len(active) == 3 else 0.35)
    offsets = np.linspace(-width * (len(active) - 1) / 2, width * (len(active) - 1) / 2, len(active))

    for (k, name, color), off in zip(active, offsets):
        m = summary["models"][k]["test_all"]
        vals = [m[mk] * 100.0 for mk in metrics_keys]
        bars = ax.bar(x + off, vals, width=width * 0.92, color=color, label=name, edgecolor="white")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(metrics_labels, fontsize=10)
    ax.set_ylabel("得分 (%)", fontsize=11)
    ax.set_ylim(0, 108)
    ax.set_title("多尺度深度学习模型与软融合集成盲测核心性能对比", fontsize=12.5, fontweight="bold")
    ax.legend(loc="lower right", frameon=True, fontsize=9.2)
    ax.grid(axis="y", alpha=0.25, linestyle=":")

    ax2 = axes[1]
    base_active = [(k, name, color) for k, name, color in MODEL_ORDER if k in summary["models"]]
    names = [name.replace(" ", "\n") for _, name, _ in base_active]
    latencies = [summary["models"][k]["avg_infer_ms"] for k, _, _ in base_active]
    colors = [color for _, _, color in base_active]
    bars2 = ax2.bar(np.arange(len(base_active)), latencies, width=0.5, color=colors, edgecolor="white")
    for b, v in zip(bars2, latencies):
        ax2.text(b.get_x() + b.get_width() / 2, v + max(latencies) * 0.03 + 0.2, f"{v:.2f} ms", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax2.set_xticks(np.arange(len(base_active)))
    ax2.set_xticklabels(names, fontsize=9.5)
    ax2.set_ylabel("单条平均推理耗时 (ms)", fontsize=11)
    ax2.set_title("单模型推理延迟对比（精度-效率权衡）", fontsize=12, fontweight="bold")
    ax2.set_ylim(0, max(latencies) * 1.25 + 1.0)
    ax2.grid(axis="y", alpha=0.25, linestyle=":")

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_confusion_matrices(summary: Dict[str, Any], label_names: Dict[int, str], out_path: Path) -> None:
    """图表 3：三模型 3×3 归一化混淆矩阵并排图（无标签重叠版）。"""
    active = [(k, name, color) for k, name, color in MODEL_ORDER if k in summary["models"]]
    n = len(active)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n + 1.0, 4.9), constrained_layout=True)
    if n == 1:
        axes = [axes]

    short_labels = [label_names[0], label_names[1], label_names[2]]
    im = None
    for idx, (ax, (k, name, _)) in enumerate(zip(axes, active)):
        cm = np.array(summary["models"][k]["test_all"]["confusion_matrix"], dtype=np.float64)
        row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
        cm_norm = cm / row_sums

        im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
        ax.set_title(
            f"{name}\nAcc={summary['models'][k]['test_all']['accuracy']*100:.2f}% | "
            f"Macro-F1={summary['models'][k]['test_all']['macro_f1']*100:.2f}%",
            fontsize=10.5,
            fontweight="bold",
            pad=10,
        )
        ax.set_xticks([0, 1, 2])
        ax.set_yticks([0, 1, 2])
        ax.set_xticklabels(short_labels, rotation=16, ha="right", fontsize=9.5)
        ax.set_xlabel("预测类别", fontsize=10)
        if idx == 0:
            ax.set_yticklabels(short_labels, fontsize=9.5)
            ax.set_ylabel("真实类别", fontsize=10.5)
        else:
            ax.set_yticklabels([])
            ax.tick_params(axis="y", length=0)

        for i in range(3):
            for j in range(3):
                val = cm_norm[i, j]
                cnt = int(cm[i, j])
                txt_color = "white" if val > 0.55 else "#1F2937"
                ax.text(j, i, f"{val*100:.1f}%\n({cnt})", ha="center", va="center", color=txt_color, fontsize=9.5, fontweight="bold")

    if im is not None:
        fig.colorbar(im, ax=axes, fraction=0.024, pad=0.025, label="行归一化比例")
    fig.suptitle("独立盲测集 3×3 混淆矩阵横向对比", fontsize=13.5, fontweight="bold")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_roc_curves(raw_payloads: Dict[str, Dict[str, Any]], label_names: Dict[int, str], out_path: Path) -> None:
    """图表 4：多分类 One-vs-Rest ROC 曲线与 Macro-AUC 对比图。"""
    active = [(k, name, color) for k, name, color in MODEL_ORDER if k in raw_payloads]
    n = len(active)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 4.6))
    if n == 1:
        axes = [axes]

    for ax, (k, name, _) in zip(axes, active):
        preds = raw_payloads[k]["test_preds"]
        y_true = np.array([int(p["label"]) for p in preds])
        y_prob = np.array([p["probs"] for p in preds], dtype=np.float64)
        y_bin = label_binarize(y_true, classes=[0, 1, 2])

        aucs = []
        for c in range(3):
            if len(np.unique(y_bin[:, c])) < 2:
                continue
            fpr, tpr, _ = roc_curve(y_bin[:, c], y_prob[:, c])
            roc_auc = auc(fpr, tpr)
            aucs.append(roc_auc)
            ax.plot(fpr, tpr, color=CLASS_COLORS[c], lw=2.2, label=f"{label_names[c]} (AUC={roc_auc:.4f})")

        macro_auc = float(np.mean(aucs)) if aucs else 0.0
        ax.plot([0, 1], [0, 1], "k--", lw=1.1, alpha=0.5, label="随机猜测基线")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.04)
        ax.set_xlabel("假阳性率 (FPR)", fontsize=10)
        ax.set_ylabel("真阳性率 (TPR)", fontsize=10)
        ax.set_title(f"{name}\nMacro-AUC = {macro_auc:.4f}", fontsize=10.8, fontweight="bold")
        ax.legend(loc="lower right", fontsize=8.8, frameon=True)
        ax.grid(alpha=0.25, linestyle=":")

    plt.suptitle("三模型多分类 One-vs-Rest ROC 曲线与 AUC 对比", fontsize=13.5, fontweight="bold", y=1.03)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_critical_zone_drift(summary: Dict[str, Any], critical_chapters: List[int], out_path: Path) -> None:
    """图表 5：第 76–85 回临界区逐回文风偏移折线图 + 第 80→81 回断层统计检验。"""
    active = [(k, name, color) for k, name, color in MODEL_ORDER if k in summary["models"]]
    fig, ax = plt.subplots(figsize=(11.5, 5.6))

    # 背景区分前 80 回与后 40 回区域
    min_ch, max_ch = min(critical_chapters), max(critical_chapters)
    ax.axvspan(min_ch - 0.5, 80.5, color="#EAF2F8", alpha=0.55, label="前80回原著盲测区（76–80回）")
    ax.axvspan(80.5, max_ch + 0.5, color="#FDEDEC", alpha=0.55, label="后40回续书盲测区（81–85回）")
    ax.axvline(80.5, color="#C0392B", linestyle="--", linewidth=2.2, label="第 80 / 81 回理论断层线")
    ax.axhline(0.5, color="#7F8C8D", linestyle=":", linewidth=1.2)

    markers = {"textcnn": "s", "macbert_large": "o", "qwen25_7b_lora": "D"}
    annot_lines: List[str] = []

    for k, name, color in active:
        cz = summary["models"][k]["critical_zone"]
        per_ch = cz["per_chapter"]
        chs = [c for c in critical_chapters if str(c) in per_ch]
        means = [per_ch[str(c)]["mean"] for c in chs]
        ses = [per_ch[str(c)]["se"] for c in chs]

        ax.errorbar(
            chs,
            means,
            yerr=ses,
            marker=markers.get(k, "o"),
            markersize=7,
            linewidth=2.3,
            capsize=4,
            color=color,
            label=name,
        )
        cht = cz.get("chapter_level_test") or cz.get("hypothesis_test", {})
        if cht:
            p_ch = cht["mann_whitney_p"]
            p_str = f"{p_ch:.2e}" if p_ch < 0.001 else f"{p_ch:.4f}"
            wp = cht.get("welch_p")
            wp_str = f", Welch p={wp:.2e}" if wp is not None else ""
            annot_lines.append(
                f"{name}: ΔS=+{cht['delta_jump']:.3f}, 章回级 MW-U p={p_str}{wp_str}"
            )

    if annot_lines:
        box_text = "第 76–80 回 vs 第 81–85 回严格章回级独立检验（n=5 vs 5）：\n" + "\n".join(annot_lines)
        ax.text(
            0.015,
            0.97,
            box_text,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=9.2,
            bbox={"boxstyle": "round,pad=0.5", "facecolor": "white", "edgecolor": "#BDC3C7", "alpha": 0.94},
        )

    ax.set_xticks(critical_chapters)
    ax.set_xticklabels([f"第{c}回" for c in critical_chapters], fontsize=10)
    ax.set_ylim(-0.05, 1.15)
    ax.set_xlabel("盲测临界章回（全程未参与训练）", fontsize=11)
    ax.set_ylabel("条件后40回文风倾向得分  S = P1 / (P0 + P1)", fontsize=11)
    ax.set_title("《红楼梦》第 76–85 回隐藏临界区盲测：文风断层逐回偏移曲线", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", frameon=True, fontsize=9.2, ncol=2)
    ax.grid(alpha=0.25, linestyle=":")

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_ablation_comparison(summary: Dict[str, Any], out_path: Path) -> None:
    """图表 6：去人名消融对照图（原始盲测集 vs 专有姓名/别称替换为“某人”）。"""
    active = [(k, name, color) for k, name, color in MODEL_ORDER if k in summary["models"]]
    fig, ax = plt.subplots(figsize=(9.5, 5.0))

    x = np.arange(len(active))
    width = 0.34
    orig_f1 = [summary["models"][k]["test_all"]["macro_f1"] * 100.0 for k, _, _ in active]
    mask_f1 = [summary["models"][k]["test_masked"]["macro_f1"] * 100.0 for k, _, _ in active]

    b1 = ax.bar(x - width / 2, orig_f1, width=width, color="#2E6F9E", label="原始盲测集（保留人物姓名）", edgecolor="white")
    b2 = ax.bar(x + width / 2, mask_f1, width=width, color="#E07A5F", label="去人名消融集（专名及别称统一替换为“某人”）", edgecolor="white")

    for i, (r1, r2, v1, v2) in enumerate(zip(b1, b2, orig_f1, mask_f1)):
        ax.text(r1.get_x() + r1.get_width() / 2, v1 + 1.0, f"{v1:.2f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
        ax.text(r2.get_x() + r2.get_width() / 2, v2 + 1.0, f"{v2:.2f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
        diff = v2 - v1
        ax.text(
            x[i],
            max(v1, v2) + 6.0,
            f"变化: {diff:+.2f}%",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="#C0392B" if diff < -3.0 else "#1E8449",
        )

    ax.set_xticks(x)
    ax.set_xticklabels([name for _, name, _ in active], fontsize=10.5)
    ax.set_ylabel("Macro-F1 (%)", fontsize=11)
    ax.set_ylim(0, 114)
    ax.set_title("去人名消融对照实验：验证模型识别依据为语言风格而非人物分布", fontsize=12.5, fontweight="bold")
    ax.legend(loc="lower right", frameon=True, fontsize=9.5)
    ax.grid(axis="y", alpha=0.25, linestyle=":")

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_ood_detection(summary: Dict[str, Any], out_path: Path) -> None:
    """图表 7：未见闭源前沿模型（Gemini/GPT）跨模型 OOD 仿写检出率对比图。"""
    active = [
        (k, name, color)
        for k, name, color in MODEL_ORDER
        if k in summary["models"] and summary["models"][k].get("ood_detection")
    ]
    if not active:
        return

    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    x = np.arange(len(active))
    det_rates = [summary["models"][k]["ood_detection"]["ai_detection_rate"] * 100.0 for k, _, _ in active]
    avg_p2 = [summary["models"][k]["ood_detection"]["mean_ai_prob"] * 100.0 for k, _, _ in active]
    n_ood = summary["models"][active[0][0]]["ood_detection"]["n"]

    width = 0.34
    b1 = ax.bar(x - width / 2, det_rates, width=width, color="#3B9A6E", label="未见闭源模型仿写检出率 (Recall@AI)", edgecolor="white")
    b2 = ax.bar(x + width / 2, avg_p2, width=width, color="#6C8EAD", label="平均 AI 仿写置信度 (Mean P2)", edgecolor="white")

    for r1, r2, v1, v2 in zip(b1, b2, det_rates, avg_p2):
        ax.text(r1.get_x() + r1.get_width() / 2, v1 + 1.2, f"{v1:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
        ax.text(r2.get_x() + r2.get_width() / 2, v2 + 1.2, f"{v2:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([name for _, name, _ in active], fontsize=10.5)
    ax.set_ylabel("百分比 (%)", fontsize=11)
    ax.set_ylim(0, 114)
    ax.set_title(f"跨模型泛化盲测（OOD，n={n_ood}）：训练未见的闭源大模型仿写检测表现", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right", frameon=True, fontsize=9.5)
    ax.grid(axis="y", alpha=0.25, linestyle=":")

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_5fold_all120(five_fold_path: Path, out_path: Path) -> None:
    """可选图表 8：MacBERT 5 折交叉验证全书 120 回无泄漏文风偏移总览图。"""
    with open(five_fold_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    preds = data.get("oof_original_preds", [])
    if not preds:
        return

    by_ch: Dict[int, List[float]] = defaultdict(list)
    for p in preds:
        p0, p1 = float(p["probs"][0]), float(p["probs"][1])
        by_ch[int(p["chapter"])].append(p1 / (p0 + p1 + 1e-12))

    chs = sorted(by_ch.keys())
    means = [float(np.mean(by_ch[c])) for c in chs]

    fig, ax = plt.subplots(figsize=(14, 5.2))
    ax.axvspan(0.5, 80.5, color="#EAF2F8", alpha=0.5, label="前80回区域")
    ax.axvspan(80.5, 120.5, color="#FDEDEC", alpha=0.5, label="后40回区域")
    ax.axvline(80.5, color="#C0392B", linestyle="--", linewidth=2.0, label="第 80 / 81 回断层线")
    ax.plot(chs, means, color="#2E6F9E", linewidth=1.8, marker="o", markersize=3.5, label="每回 OOF 后40回文风得分")

    # 标注红学界著名争议章回（第64、67回）
    for anomaly_ch in (64, 67):
        if anomaly_ch in by_ch:
            y_val = float(np.mean(by_ch[anomaly_ch]))
            ax.annotate(
                f"第{anomaly_ch}回",
                xy=(anomaly_ch, y_val),
                xytext=(anomaly_ch - 6, min(0.95, y_val + 0.14)),
                arrowprops={"arrowstyle": "->", "color": "#8E44AD", "lw": 1.2},
                fontsize=9,
                color="#8E44AD",
                fontweight="bold",
            )

    ax.set_xlim(0, 121)
    ax.set_ylim(-0.05, 1.08)
    ax.set_xlabel("《红楼梦》章回序号（第 1–120 回全书无泄漏 OOF 盲测）", fontsize=11)
    ax.set_ylabel("条件后40回文风倾向得分  S = P1 / (P0 + P1)", fontsize=11)
    ax.set_title("MacBERT-Large 分层 5 折交叉验证：《红楼梦》全书 120 回文风演变全景图", fontsize=13, fontweight="bold")
    ax.legend(loc="upper left", frameon=True, fontsize=9.5)
    ax.grid(alpha=0.25, linestyle=":")

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _extract_error_cases(
    raw_payloads: Dict[str, Dict[str, Any]],
    test_records: List[Dict[str, Any]],
    label_names: Dict[int, str],
) -> List[Dict[str, Any]]:
    """自动抽取 5 条高价值案例（例如小模型错判而大模型纠正的段落），直接供报告分析。"""
    text_by_id = {r["id"]: r["text"] for r in test_records}
    preds_by_model = {k: {p["id"]: p for p in v["test_preds"]} for k, v in raw_payloads.items()}
    cases: List[Dict[str, Any]] = []

    if "textcnn" in preds_by_model and ("qwen25_7b_lora" in preds_by_model or "macbert_large" in preds_by_model):
        strong_key = "qwen25_7b_lora" if "qwen25_7b_lora" in preds_by_model else "macbert_large"
        for rec_id, p_small in preds_by_model["textcnn"].items():
            p_big = preds_by_model[strong_key].get(rec_id)
            if not p_big:
                continue
            if p_small["pred"] != p_small["label"] and p_big["pred"] == p_big["label"]:
                cases.append(
                    {
                        "id": rec_id,
                        "chapter": p_small["chapter"],
                        "true_label": label_names[int(p_small["label"])],
                        "textcnn_pred": label_names[int(p_small["pred"])],
                        "strong_model": strong_key,
                        "strong_pred": label_names[int(p_big["pred"])],
                        "strong_probs": p_big["probs"],
                        "excerpt": text_by_id.get(rec_id, "")[:160] + "……",
                    }
                )
            if len(cases) >= 5:
                break
    return cases


def _write_markdown_report(summary: Dict[str, Any], out_md: Path) -> None:
    """自动生成可直接复制进课程报告第 4 部分的 Markdown 实验结果总表。"""
    lines = [
        "# 实验评估结果自动汇总报告",
        "",
        "## 一、三组跨量级模型独立盲测集核心性能对比",
        "",
        "| 模型 | 参数量 | Accuracy | Macro-P | Macro-R | Macro-F1 | Macro-AUC | 单条耗时 (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for k, name, _ in MODEL_ORDER_WITH_ENSEMBLE:
        if k not in summary["models"]:
            continue
        m = summary["models"][k]
        t = m["test_all"]
        p_cnt = m["param_count"]
        p_str = "集成(三模型)" if k == "ensemble_3models" else (f"{p_cnt/1e9:.2f}B" if p_cnt >= 1e9 else f"{p_cnt/1e6:.1f}M")
        lines.append(
            f"| {name} | {p_str} | {t['accuracy']*100:.2f}% | {t['macro_precision']*100:.2f}% | "
            f"{t['macro_recall']*100:.2f}% | **{t['macro_f1']*100:.2f}%** | {t['macro_auc']:.4f} | {m['avg_infer_ms']:.2f} |"
        )

    lines += [
        "",
        "## 二、第 76–85 回临界区文风断层统计显著性检验（严格章回级独立主检验，n=5 vs 5）",
        "",
        "> 说明：为避免同一章回内多段落相关性导致的伪重复（Pseudoreplication），主检验先将每回聚合为单一章回均值（n=5 vs 5，精确单侧 Mann-Whitney U 理论下限 p = 1/C(10,5) = 0.00397）；同时附段落级统计作探索性参考。",
        "",
        "| 模型 | 76–80回均值 S | 81–85回均值 S | 跃迁 ΔS | 章回级 MW-U (精确 p) | 章回级 Welch p | 段落级参考 (p / d) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for k, name, _ in MODEL_ORDER_WITH_ENSEMBLE:
        if k not in summary["models"]:
            continue
        cz = summary["models"][k]["critical_zone"]
        cht = cz.get("chapter_level_test", {})
        ht = cz.get("hypothesis_test", {})
        if not cht:
            continue
        p_ch = f"{cht['mann_whitney_p']:.5f}"
        wp_ch = f"{cht['welch_p']:.2e}"
        ref_str = f"{ht['mann_whitney_p']:.2e} / d={ht['cohen_d']:.2f}" if ht else "-"
        lines.append(
            f"| {name} | {cht['front_chapters_mean']:.4f} | {cht['back_chapters_mean']:.4f} | "
            f"+{cht['delta_jump']:.4f} | {cht['mann_whitney_u']:.1f} (**p={p_ch}**) | {wp_ch} | {ref_str} |"
        )

    all120_ht = summary.get("all120_chapter_level_test")
    if all120_ht:
        lines += [
            "",
            f"- **全书 120 回 5 折盲测章回级独立检验（前 80 回 n={all120_ht['n_front_chapters']} vs 后 40 回 n={all120_ht['n_back_chapters']}）**："
            f"均值 `{all120_ht['front_chapters_mean']:.4f}` → `{all120_ht['back_chapters_mean']:.4f}`（ΔS = **+{all120_ht['delta_jump']:.4f}**），"
            f"章回级 Mann-Whitney U = `{all120_ht['mann_whitney_u']:.1f}`（**p = {all120_ht['mann_whitney_p']:.2e}**），"
            f"Welch t = `{all120_ht['welch_t']:.2f}`（**p = {all120_ht['welch_p']:.2e}**），Cohen's d = **{all120_ht['cohen_d']:.2f}**。",
        ]

    lines += [
        "",
        "## 三、去人名消融实验与跨模型 OOD 泛化检测",
        "",
        "| 模型 | 原始 Macro-F1 | 去人名(“某人”) Macro-F1 | 消融变化 | 未见闭源模型 OOD 检出率 |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for k, name, _ in MODEL_ORDER_WITH_ENSEMBLE:
        if k not in summary["models"]:
            continue
        m = summary["models"][k]
        f1_o = m["test_all"]["macro_f1"] * 100.0
        f1_m = m["test_masked"]["macro_f1"] * 100.0
        ood = m.get("ood_detection", {})
        ood_str = f"{ood['ai_detection_rate']*100:.1f}% (n={ood['n']})" if ood else "N/A"
        lines.append(f"| {name} | {f1_o:.2f}% | {f1_m:.2f}% | {f1_m - f1_o:+.2f}% | {ood_str} |")

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_evaluation_and_plots(config_path: str | Path | None = None) -> Dict[str, Any]:
    """一键汇总所有可用模型的预测结果，输出核心指标与全套可视化图表。"""
    cfg = load_config(config_path)
    setup_chinese_matplotlib()

    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
    fig_dir = resolve_path(cfg["paths"]["figures_dir"])
    fig_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    label_names = {int(k): v for k, v in cfg["data"]["label_names"].items()}
    critical_chapters = sorted(int(c) for c in cfg["data"]["split"]["critical_chapters"])

    raw_payloads: Dict[str, Dict[str, Any]] = {}
    for k, _, _ in MODEL_ORDER:
        fp = metrics_dir / f"preds_{k}.json"
        if fp.exists():
            with open(fp, "r", encoding="utf-8") as f:
                raw_payloads[k] = json.load(f)

    if not raw_payloads:
        raise FileNotFoundError(f"在 {metrics_dir} 未找到任何模型预测文件（preds_*.json）。请先训练模型。")

    ens_payload = _build_ensemble_payload(raw_payloads)
    if ens_payload is not None:
        raw_payloads["ensemble_3models"] = ens_payload

    summary: Dict[str, Any] = {
        "label_names": label_names,
        "critical_chapters": critical_chapters,
        "models": {},
    }

    for k, display_name, _ in MODEL_ORDER_WITH_ENSEMBLE:
        if k not in raw_payloads:
            continue
        p = raw_payloads[k]
        test_all = p["test_preds"]
        test_crit = [r for r in test_all if r.get("test_subset") == "critical_zone"]
        test_rand = [r for r in test_all if r.get("test_subset") == "global_random"]
        test_masked = p.get("test_masked_preds", [])
        ood_preds = p.get("ood_preds", [])

        ood_info = {}
        if ood_preds:
            ai_hits = sum(1 for r in ood_preds if int(r["pred"]) == 2)
            ood_info = {
                "n": len(ood_preds),
                "ai_hits": ai_hits,
                "ai_detection_rate": round(ai_hits / len(ood_preds), 4),
                "mean_ai_prob": round(float(np.mean([r["probs"][2] for r in ood_preds])), 4),
            }

        summary["models"][k] = {
            "display_name": display_name,
            "param_count": int(p.get("param_count", 0)),
            "train_seconds": float(p.get("train_seconds", 0.0)),
            "avg_infer_ms": float(p.get("avg_infer_ms", 0.0)),
            "test_all": _compute_cls_metrics(test_all),
            "test_global_random": _compute_cls_metrics(test_rand),
            "test_critical_zone_cls": _compute_cls_metrics(test_crit),
            "test_masked": _compute_cls_metrics(test_masked),
            "critical_zone": _compute_critical_zone_stats(test_all, critical_chapters),
            "ood_detection": ood_info,
        }

    # 提取典型误差对照案例
    test_path = proc_dir / "test.jsonl"
    if test_path.exists():
        summary["error_cases"] = _extract_error_cases(raw_payloads, read_jsonl(test_path), label_names)

    five_fold_file = metrics_dir / "macbert_5fold_all120.json"
    if five_fold_file.exists():
        oof_data = json.loads(five_fold_file.read_text(encoding="utf-8")).get("oof_original_preds", [])
        by_ch_oof: Dict[int, List[float]] = defaultdict(list)
        for rec in oof_data:
            p0, p1 = float(rec["probs"][0]), float(rec["probs"][1])
            by_ch_oof[int(rec["chapter"])].append(p1 / (p0 + p1 + 1e-12))
        f80_ch = np.array([float(np.mean(by_ch_oof[c])) for c in range(1, 81) if c in by_ch_oof], dtype=np.float64)
        b40_ch = np.array([float(np.mean(by_ch_oof[c])) for c in range(81, 121) if c in by_ch_oof], dtype=np.float64)
        if len(f80_ch) >= 2 and len(b40_ch) >= 2:
            u120, p120 = stats.mannwhitneyu(b40_ch, f80_ch, alternative="greater")
            t120, tp120 = stats.ttest_ind(b40_ch, f80_ch, equal_var=False, alternative="greater")
            pooled120 = np.sqrt(
                ((len(f80_ch) - 1) * f80_ch.var(ddof=1) + (len(b40_ch) - 1) * b40_ch.var(ddof=1))
                / max(len(f80_ch) + len(b40_ch) - 2, 1)
            )
            summary["all120_chapter_level_test"] = {
                "granularity": "chapter_independent_all120_5fold_oof",
                "n_front_chapters": int(len(f80_ch)),
                "n_back_chapters": int(len(b40_ch)),
                "front_chapters_mean": round(float(f80_ch.mean()), 4),
                "back_chapters_mean": round(float(b40_ch.mean()), 4),
                "delta_jump": round(float(b40_ch.mean() - f80_ch.mean()), 4),
                "mann_whitney_u": round(float(u120), 2),
                "mann_whitney_p": float(p120),
                "welch_t": round(float(t120), 4),
                "welch_p": float(tp120),
                "cohen_d": round(float((b40_ch.mean() - f80_ch.mean()) / (pooled120 + 1e-12)), 3),
                "significant_001": bool(p120 < 0.01),
            }

    with open(metrics_dir / "evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    _write_markdown_report(summary, metrics_dir / "evaluation_report.md")

    # 依次生成所有核心科研图表
    _plot_metrics_comparison(summary, fig_dir / "02_model_metrics_comparison.png")
    _plot_confusion_matrices(summary, label_names, fig_dir / "03_confusion_matrices.png")
    _plot_roc_curves(raw_payloads, label_names, fig_dir / "04_roc_curves_ovr.png")
    _plot_critical_zone_drift(summary, critical_chapters, fig_dir / "05_critical_zone_drift_76_85.png")
    _plot_ablation_comparison(summary, fig_dir / "06_name_masking_ablation.png")
    _plot_ood_detection(summary, fig_dir / "07_ood_cross_model_detection.png")

    if five_fold_file.exists():
        _plot_5fold_all120(five_fold_file, fig_dir / "08_all120_chapters_5fold_drift.png")

    print("✅ 全量评估与可视化图表生成完毕！")
    print(f"   指标汇总 JSON : {metrics_dir / 'evaluation_summary.json'}")
    print(f"   报告表格 MD   : {metrics_dir / 'evaluation_report.md'}")
    print(f"   高清图表目录  : {fig_dir}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="运行多模型全量评估并生成报告图表")
    parser.add_argument("--config", type=str, default=None, help="配置文件路径")
    args = parser.parse_args()
    run_evaluation_and_plots(config_path=args.config)


if __name__ == "__main__":
    main()
