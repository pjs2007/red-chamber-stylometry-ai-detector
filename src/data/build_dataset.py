"""数据集总装脚本：统一清洗、方案 A 防泄漏划分、去人名消融集构建与质检出图。

划分规范（方案 A：临界区 + 全域分层随机双轨防泄漏划分）：
  - 独立盲测集（test.jsonl）：
      1) 连续临界区：第 76–85 回（共 10 回，专用于无泄漏文风断层检验）
      2) 全域随机回：从 1–75 回随机抽 8 回 + 从 86–120 回随机抽 5 回
      3) 上述测试章回对应锚定生成的 AI 仿写
  - 验证集（val.jsonl）：剩余章回中分层抽取前 80 回 10 回 + 后 40 回 5 回及对应 AI 仿写
  - 训练集（train.jsonl）：其余全部章回及对应 AI 仿写
  - 去人名消融集（test_masked.jsonl）：对 test.jsonl 统一按词长倒序将专有姓名/别称替换为“某人”
  - 跨模型 OOD 盲测集（ood_test.jsonl）：合并 data/ood/*.jsonl 中闭源模型生成的仿写样本
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np

from src.data.clean_utils import (
    CharacterNameMasker,
    char_ngrams,
    compute_text_surface_stats,
    is_dirty_ai_sample,
    max_overlap_ratio,
    trim_to_length_window,
)
from src.data.parse_hongloumeng import chunk_chapter_sentences_overlap, split_into_chapters
from src.utils import (
    load_config,
    read_jsonl,
    resolve_path,
    seed_everything,
    setup_chinese_matplotlib,
    write_jsonl,
)


def compute_chapter_splits(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """按固定随机种子生成严格按章回切分的方案 A 划分清单。"""
    seed = int(cfg["project"]["seed"])
    rng = random.Random(seed)
    sc = cfg["data"]["split"]

    critical = sorted(int(c) for c in sc["critical_chapters"])
    crit_set = set(critical)

    front_pool = [c for c in range(1, 81) if c not in crit_set]
    back_pool = [c for c in range(81, 121) if c not in crit_set]

    rand_test_front = sorted(rng.sample(front_pool, int(sc["random_test_front_n"])))
    rand_test_back = sorted(rng.sample(back_pool, int(sc["random_test_back_n"])))
    test_chapters = sorted(critical + rand_test_front + rand_test_back)
    test_set = set(test_chapters)

    rem_front = [c for c in front_pool if c not in test_set]
    rem_back = [c for c in back_pool if c not in test_set]

    val_front = sorted(rng.sample(rem_front, int(sc["val_front_n"])))
    val_back = sorted(rng.sample(rem_back, int(sc["val_back_n"])))
    val_chapters = sorted(val_front + val_back)
    val_set = set(val_chapters)

    train_chapters = sorted(c for c in range(1, 121) if c not in test_set and c not in val_set)

    assert len(set(train_chapters) & val_set) == 0
    assert len(set(train_chapters) & test_set) == 0
    assert len(val_set & test_set) == 0
    assert len(train_chapters) + len(val_chapters) + len(test_chapters) == 120

    return {
        "seed": seed,
        "critical_chapters": critical,
        "random_test_front": rand_test_front,
        "random_test_back": rand_test_back,
        "test_chapters": test_chapters,
        "val_chapters": val_chapters,
        "train_chapters": train_chapters,
    }


def _plot_length_qa(all_records: List[Dict[str, Any]], label_names: Dict[int, str], out_fig: Path) -> None:
    """绘制图表 1：三类样本字数分布直方图与样本量分布（去伪特征质检图）。"""
    setup_chinese_matplotlib()
    colors = {0: "#2E6F9E", 1: "#D96B43", 2: "#3B9A6E"}

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # 左图：三类样本字数分布直方图 + 均值竖线
    ax = axes[0]
    bins = np.linspace(340, 510, 18)
    for lbl in (0, 1, 2):
        lens = [r["char_len"] for r in all_records if r["label"] == lbl]
        if not lens:
            continue
        mean_l = float(np.mean(lens))
        ax.hist(
            lens,
            bins=bins,
            alpha=0.45,
            density=True,
            color=colors[lbl],
            edgecolor="white",
            label=f"{label_names[lbl]} (n={len(lens)}, 均值={mean_l:.1f}字)",
        )
        ax.axvline(mean_l, color=colors[lbl], linestyle="--", linewidth=1.8)

    ax.set_title("三类样本文本字数分布对齐质检（去长度伪特征）", fontsize=12, fontweight="bold")
    ax.set_xlabel("单条样本字数（汉字+全角标点）", fontsize=11)
    ax.set_ylabel("概率密度", fontsize=11)
    ax.legend(frameon=True, fontsize=9.5)
    ax.grid(alpha=0.25, linestyle=":")

    # 右图：Train / Val / Test 分层样本量堆叠柱状图
    ax2 = axes[1]
    splits = ["train", "val", "test"]
    split_cn = ["训练集\n(Train)", "验证集\n(Val)", "独立盲测集\n(Test)"]
    x = np.arange(len(splits))
    bottom = np.zeros(len(splits))
    for lbl in (0, 1, 2):
        counts = np.array(
            [sum(1 for r in all_records if r["split"] == sp and r["label"] == lbl) for sp in splits]
        )
        bars = ax2.bar(x, counts, bottom=bottom, width=0.52, color=colors[lbl], label=label_names[lbl])
        for xi, c, b in zip(x, counts, bottom):
            if c > 0:
                ax2.text(xi, b + c / 2, str(int(c)), ha="center", va="center", color="white", fontweight="bold", fontsize=10)
        bottom += counts

    for xi, tot in zip(x, bottom):
        ax2.text(xi, tot + 18, f"共 {int(tot)}", ha="center", va="bottom", fontweight="bold", fontsize=10)

    ax2.set_xticks(x)
    ax2.set_xticklabels(split_cn, fontsize=10.5)
    ax2.set_ylabel("样本条数", fontsize=11)
    ax2.set_title("方案 A 按章回防泄漏划分样本分布", fontsize=12, fontweight="bold")
    ax2.legend(frameon=True, fontsize=9.5)
    ax2.grid(axis="y", alpha=0.25, linestyle=":")
    ax2.set_ylim(0, max(bottom) * 1.15 + 10)

    plt.tight_layout()
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_fig, bbox_inches="tight")
    plt.close(fig)
    print(f"📊 已生成质检图：{out_fig}")


def build_all_datasets(config_path: str | Path | None = None) -> Dict[str, Any]:
    """执行全量清洗、去重、方案 A 划分、去人名消融集与 OOD 盲测集组装。"""
    cfg = load_config(config_path)
    seed_everything(int(cfg["project"]["seed"]))

    novel_path = resolve_path(cfg["paths"]["novel_chunks"])
    ai_path = resolve_path(cfg["paths"]["ai_generated"])
    ood_dir = resolve_path(cfg["paths"]["ood_dir"])
    lexicon_path = resolve_path(cfg["paths"]["lexicon"])
    out_dir = resolve_path(cfg["paths"]["processed_dir"])
    fig_dir = resolve_path(cfg["paths"]["figures_dir"])

    min_c = int(cfg["data"]["min_chars"])
    max_c = int(cfg["data"]["max_chars"])
    label_names = {int(k): v for k, v in cfg["data"]["label_names"].items()}

    split_info = compute_chapter_splits(cfg)
    crit_set = set(split_info["critical_chapters"])
    test_set = set(split_info["test_chapters"])
    val_set = set(split_info["val_chapters"])

    def assign_split(chapter: int) -> Tuple[str, str]:
        if chapter in test_set:
            sub = "critical_zone" if chapter in crit_set else "global_random"
            return "test", sub
        if chapter in val_set:
            return "val", "val"
        return "train", "train"

    novel_raw = read_jsonl(novel_path)
    ai_raw = read_jsonl(ai_path) if ai_path.exists() else []
    if not ai_raw:
        raise FileNotFoundError(
            f"未找到生成的 AI 仿写文件：{ai_path}。请先运行 src/data/generate_ai_data.py。"
        )

    seen_hashes: set[str] = set()
    cleaned_novel: List[Dict[str, Any]] = []
    novel_ngrams: set[str] = set()

    for rec in novel_raw:
        txt = trim_to_length_window(rec["text"], min_chars=min_c, max_chars=max_c)
        if txt is None:
            continue
        h = hashlib.md5(txt.encode("utf-8")).hexdigest()
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        ch = int(rec["chapter"])
        sp, sub = assign_split(ch)
        novel_ngrams.update(char_ngrams(txt, n=10))
        cleaned_novel.append(
            {
                "id": rec["id"],
                "label": 0 if ch <= 80 else 1,
                "chapter": ch,
                "split": sp,
                "test_subset": sub,
                "source_model": rec.get("source_model", "original"),
                "prompt_mode": "original",
                "char_len": len(txt),
                "text": txt,
            }
        )

    cleaned_ai: List[Dict[str, Any]] = []
    rejected_overlap = 0
    rejected_dirty_ai: Counter[str] = Counter()
    ai_train_ngrams: set[str] = set()

    # 先处理训练/验证回的 AI 样本，再过滤测试回中与训练集高重叠的 AI 样本，杜绝跨集重复
    ai_sorted = sorted(ai_raw, key=lambda r: (1 if int(r["chapter"]) in test_set else 0, r["id"]))
    for rec in ai_sorted:
        txt = trim_to_length_window(rec["text"], min_chars=min_c, max_chars=max_c)
        if txt is None:
            continue
        dirty, reason = is_dirty_ai_sample(txt)
        if dirty:
            rejected_dirty_ai[reason] += 1
            continue
        h = hashlib.md5(txt.encode("utf-8")).hexdigest()
        if h in seen_hashes:
            continue
        if max_overlap_ratio(txt, novel_ngrams, n=10) > 0.15:
            rejected_overlap += 1
            continue
        ch = int(rec["chapter"])
        sp, sub = assign_split(ch)
        if sp == "test" and ai_train_ngrams and max_overlap_ratio(txt, ai_train_ngrams, n=15) > 0.15:
            rejected_dirty_ai["cross_split_ai_overlap"] += 1
            continue
        if sp != "test":
            ai_train_ngrams.update(char_ngrams(txt, n=15))
        seen_hashes.add(h)
        cleaned_ai.append(
            {
                "id": rec["id"],
                "label": 2,
                "chapter": ch,
                "split": sp,
                "test_subset": sub,
                "source_model": rec.get("source_model", "open_llm"),
                "prompt_mode": rec.get("prompt_mode", "mixed"),
                "char_len": len(txt),
                "text": txt,
            }
        )

    all_records = cleaned_novel + cleaned_ai
    rng = random.Random(int(cfg["project"]["seed"]))

    train_recs = [r for r in all_records if r["split"] == "train"]
    val_recs = [r for r in all_records if r["split"] == "val"]
    test_recs = [r for r in all_records if r["split"] == "test"]

    # V3 可选：仅对训练集后40回（类别1）进行 50% 句级滑动窗口增广，绝不触碰 Val/Test
    aug_cfg = cfg["data"].get("augmentation", {})
    aug_back40_added = 0
    raw_novel_path = resolve_path(cfg["paths"]["raw_novel"])
    if aug_cfg.get("train_back40_sliding_window", False) and raw_novel_path.exists():
        chapters_map = split_into_chapters(raw_novel_path.read_text(encoding="utf-8"))
        stride_ratio = float(aug_cfg.get("stride_ratio", 0.5))
        train_set = set(split_info["train_chapters"])
        for ch in sorted(c for c in train_set if c >= 81):
            ov_chunks = chunk_chapter_sentences_overlap(
                chapters_map[ch],
                min_chars=min_c,
                max_chars=max_c,
                target_chars=int(cfg["data"]["target_chars"]),
                stride_ratio=stride_ratio,
            )
            for idx, raw_chunk in enumerate(ov_chunks, start=1):
                txt = trim_to_length_window(raw_chunk, min_chars=min_c, max_chars=max_c)
                if txt is None:
                    continue
                h = hashlib.md5(txt.encode("utf-8")).hexdigest()
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
                train_recs.append(
                    {
                        "id": f"hlm_aug_ch{ch:03d}_{idx:03d}",
                        "label": 1,
                        "chapter": ch,
                        "split": "train",
                        "test_subset": "train",
                        "source_model": "original_back40_aug",
                        "prompt_mode": "sliding_window_aug",
                        "char_len": len(txt),
                        "text": txt,
                    }
                )
                aug_back40_added += 1
        print(f"✨ V3 训练集类别平衡增广：为后40回训练章回新增 {aug_back40_added} 条 50% 滑窗样本（Val/Test 零改动）。")

    rng.shuffle(train_recs)
    rng.shuffle(val_recs)
    test_recs.sort(key=lambda r: (r["chapter"], r["label"], r["id"]))

    # 生成去人名消融对照集（按词长倒序将专有姓名/别称替换为“某人”）
    masker = CharacterNameMasker(lexicon_path, mask_token=cfg["data"]["ablation"]["mask_token"])
    test_masked_recs: List[Dict[str, Any]] = []
    total_masks = 0
    for r in test_recs:
        m_text, m_count = masker.mask(r["text"])
        total_masks += m_count
        item = dict(r)
        item["text"] = m_text
        item["char_len"] = len(m_text)
        item["mask_count"] = m_count
        test_masked_recs.append(item)

    # 汇总 data/ood/*.jsonl 中的闭源跨模型 OOD 仿写样本
    ood_recs: List[Dict[str, Any]] = []
    if ood_dir.exists():
        for fp in sorted(ood_dir.glob("*.jsonl")):
            for rec in read_jsonl(fp):
                txt = trim_to_length_window(rec["text"], min_chars=min_c, max_chars=max_c)
                if txt is None:
                    continue
                ood_recs.append(
                    {
                        "id": rec["id"],
                        "label": 2,
                        "chapter": int(rec.get("chapter", 0)),
                        "split": "ood_test",
                        "test_subset": "ood_closed_source",
                        "source_model": rec.get("source_model", fp.stem),
                        "prompt_mode": rec.get("prompt_mode", "ood_imitation"),
                        "char_len": len(txt),
                        "text": txt,
                    }
                )

    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(train_recs, out_dir / "train.jsonl")
    write_jsonl(val_recs, out_dir / "val.jsonl")
    write_jsonl(test_recs, out_dir / "test.jsonl")
    write_jsonl(test_masked_recs, out_dir / "test_masked.jsonl")
    write_jsonl(ood_recs, out_dir / "ood_test.jsonl")

    stats = {
        "split_manifest": split_info,
        "counts_by_split": {
            "train": dict(Counter(r["label"] for r in train_recs)),
            "val": dict(Counter(r["label"] for r in val_recs)),
            "test": dict(Counter(r["label"] for r in test_recs)),
            "test_critical_zone": dict(
                Counter(r["label"] for r in test_recs if r["test_subset"] == "critical_zone")
            ),
            "test_global_random": dict(
                Counter(r["label"] for r in test_recs if r["test_subset"] == "global_random")
            ),
            "ood_test": len(ood_recs),
        },
        "surface_stats_by_label": {
            label_names[lbl]: compute_text_surface_stats([r["text"] for r in all_records if r["label"] == lbl])
            for lbl in (0, 1, 2)
        },
        "ai_source_breakdown": dict(Counter(r["source_model"] for r in cleaned_ai)),
        "ood_source_breakdown": dict(Counter(r["source_model"] for r in ood_recs)),
        "rejected_overlap_ai": rejected_overlap,
        "rejected_dirty_ai": dict(rejected_dirty_ai),
        "train_back40_augmented_added": aug_back40_added,
        "ablation_mask_summary": {
            "mask_token": masker.mask_token,
            "lexicon_size": len(masker.names),
            "total_replacements_in_test": total_masks,
            "avg_replacements_per_test_sample": round(total_masks / max(len(test_recs), 1), 2),
        },
    }

    with open(out_dir / "dataset_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    _plot_length_qa(all_records, label_names, fig_dir / "01_dataset_length_distribution.png")

    print("✅ 数据集总装完成！")
    print(f"   Train: {len(train_recs)} | Val: {len(val_recs)} | Test: {len(test_recs)} | OOD: {len(ood_recs)}")
    print(f"   测试集去人名消融：共替换 {total_masks} 次（均值 {stats['ablation_mask_summary']['avg_replacements_per_test_sample']} 次/条）")
    print(f"   统计文件：{out_dir / 'dataset_stats.json'}")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="构建方案 A 防泄漏数据集与去人名消融集")
    parser.add_argument("--config", type=str, default=None, help="配置文件路径")
    args = parser.parse_args()
    build_all_datasets(config_path=args.config)


if __name__ == "__main__":
    main()
