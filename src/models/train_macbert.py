"""中型双向 Transformer 模型：hfl/chinese-macbert-large (~325M) V3 双池化微调、推理与 5 折扫描模块。

V3 关键架构升级：
  - 采用 Mean Pooling + Max Pooling 双路拼接分类头（LayerNorm + Dropout + Linear），
    替代仅依赖句首 [CLS] 的标准头，更充分捕获 450 字长段落的全局虚词密度与局部风格强信号；
  - 配合 lr=1.2e-5、weight_decay=0.02、label_smoothing=0.05，彻底抑制小样本过拟合；
  - 纯 PyTorch + BF16 混合精度，离线可完整重加载，无缝兼容 FastAPI 实时服务。
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

from src.data.clean_utils import clean_text
from src.utils import load_config, read_jsonl, resolve_path, seed_everything


class HFTextDataset(Dataset):
    def __init__(self, records: List[Dict[str, Any]], tokenizer, max_len: int = 512) -> None:
        self.records = records
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]
        enc = self.tokenizer(
            rec["text"],
            truncation=True,
            max_length=self.max_len,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(int(rec["label"]), dtype=torch.long),
        }


class MacBERTDualPoolClassifier(nn.Module):
    """MacBERT-Large + 全序列 Mean/Max 双池化分类头（专为长段落文风辨析设计）。"""

    def __init__(self, encoder: nn.Module, hidden_size: int, num_labels: int = 3, dropout: float = 0.2) -> None:
        super().__init__()
        self.encoder = encoder
        self.norm = nn.LayerNorm(hidden_size * 2)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size * 2, num_labels)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        seq = out.last_hidden_state  # [B, L, H]
        mask = attention_mask.unsqueeze(-1).type_as(seq)  # [B, L, 1]

        # Masked Mean Pooling：捕获全段虚词与句法整体分布
        mean_pool = (seq * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        # Masked Max Pooling：捕获局部最具辨识度的风格短语
        seq_masked = seq.masked_fill(mask == 0, -1e4)
        max_pool = seq_masked.max(dim=1).values

        feat = self.dropout(self.norm(torch.cat([mean_pool, max_pool], dim=-1)))
        return self.classifier(feat)


def _class_weights(records: List[Dict[str, Any]], num_classes: int = 3) -> torch.Tensor:
    counts = np.zeros(num_classes, dtype=np.float64)
    for r in records:
        counts[int(r["label"])] += 1.0
    counts = np.maximum(counts, 1.0)
    w = counts.sum() / (num_classes * counts)
    return torch.tensor(w, dtype=torch.float32)


@torch.inference_mode()
def predict_hf_records(
    model: nn.Module,
    tokenizer,
    records: List[Dict[str, Any]],
    max_len: int,
    batch_size: int,
    device: torch.device,
    use_bf16: bool = True,
) -> Tuple[List[Dict[str, Any]], float]:
    model.eval()
    ds = HFTextDataset(records, tokenizer, max_len=max_len)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda"))
    all_probs: List[np.ndarray] = []

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda" and use_bf16)):
            logits = model(input_ids=input_ids, attention_mask=attention_mask)
            if hasattr(logits, "logits"):
                logits = logits.logits
        probs = F.softmax(logits.float(), dim=-1).cpu().numpy()
        all_probs.append(probs)
    if device.type == "cuda":
        torch.cuda.synchronize()
    avg_ms = (time.perf_counter() - t0) * 1000.0 / max(len(records), 1)

    probs_arr = np.concatenate(all_probs, axis=0) if all_probs else np.zeros((0, 3))
    out: List[Dict[str, Any]] = []
    for rec, p in zip(records, probs_arr):
        out.append(
            {
                "id": rec["id"],
                "chapter": int(rec.get("chapter", 0)),
                "label": int(rec["label"]),
                "pred": int(np.argmax(p)),
                "probs": [round(float(v), 6) for v in p],
                "test_subset": rec.get("test_subset", ""),
                "source_model": rec.get("source_model", ""),
                "char_len": int(rec.get("char_len", len(rec["text"]))),
            }
        )
    return out, round(avg_ms, 3)


def _fit_macbert(
    train_recs: List[Dict[str, Any]],
    val_recs: List[Dict[str, Any]],
    model_id: str,
    max_len: int,
    batch_size: int,
    grad_accum: int,
    lr: float,
    weight_decay: float,
    warmup_ratio: float,
    epochs: int,
    device: torch.device,
    label_smoothing: float = 0.05,
    dropout: float = 0.2,
) -> Tuple[MacBERTDualPoolClassifier, Any, Any, Dict[str, Any]]:
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    hf_config = AutoConfig.from_pretrained(model_id)
    encoder = AutoModel.from_pretrained(model_id, config=hf_config)
    model = MacBERTDualPoolClassifier(
        encoder=encoder,
        hidden_size=int(hf_config.hidden_size),
        num_labels=3,
        dropout=dropout,
    ).to(device)

    train_ds = HFTextDataset(train_recs, tokenizer, max_len=max_len)
    val_ds = HFTextDataset(val_recs, tokenizer, max_len=max_len)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda"))

    criterion = nn.CrossEntropyLoss(
        weight=_class_weights(train_recs, 3).to(device),
        label_smoothing=label_smoothing,
    )
    # 分类头采用 5x 学习率以加速与预训练骨干的对齐
    head_params = list(model.norm.parameters()) + list(model.classifier.parameters())
    backbone_params = list(model.encoder.parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": lr, "weight_decay": weight_decay},
            {"params": head_params, "lr": lr * 5.0, "weight_decay": weight_decay},
        ]
    )
    total_steps = max(1, (len(train_loader) // max(grad_accum, 1)) * epochs)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=int(total_steps * warmup_ratio), num_training_steps=total_steps
    )

    best_f1 = -1.0
    best_state = None
    history: List[Dict[str, float]] = []
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        running_loss = 0.0
        pbar = tqdm(train_loader, desc=f"[MacBERT-Large-V3] Epoch {epoch}/{epochs}", leave=False)
        for step, batch in enumerate(pbar, start=1):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = criterion(logits, labels) / max(grad_accum, 1)

            loss.backward()
            running_loss += loss.item() * max(grad_accum, 1) * len(labels)

            if step % grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        train_loss = running_loss / max(len(train_recs), 1)
        model.eval()
        y_true, y_pred = [], []
        with torch.inference_mode():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device, non_blocking=True)
                attention_mask = batch["attention_mask"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    logits = model(input_ids=input_ids, attention_mask=attention_mask)
                y_pred.extend(logits.argmax(dim=-1).cpu().tolist())
                y_true.extend(batch["labels"].tolist())

        val_acc = accuracy_score(y_true, y_pred)
        val_f1 = f1_score(y_true, y_pred, average="macro")
        history.append(
            {"epoch": epoch, "train_loss": round(train_loss, 4), "val_acc": round(val_acc, 4), "val_macro_f1": round(val_f1, 4)}
        )
        print(f"   Epoch {epoch}/{epochs} | loss={train_loss:.4f} | val_acc={val_acc:.4f} | val_macro_f1={val_f1:.4f}")

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    train_seconds = round(time.perf_counter() - t0, 2)
    if best_state is not None:
        model.load_state_dict(best_state)
    param_count = sum(p.numel() for p in model.parameters())
    return model, tokenizer, hf_config, {
        "param_count": param_count,
        "train_seconds": train_seconds,
        "best_val_macro_f1": round(best_f1, 4),
        "history": history,
    }


def train_and_evaluate_macbert(config_path: str | Path | None = None) -> Dict[str, Any]:
    """主入口：V3 双池化微调 hfl/chinese-macbert-large 并保存离线可用权重与盲测预测结果。"""
    cfg = load_config(config_path)
    seed_everything(int(cfg["project"]["seed"]))

    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    ckpt_dir = resolve_path(cfg["paths"]["checkpoints_dir"]) / "macbert_large"
    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    train_recs = read_jsonl(proc_dir / "train.jsonl")
    val_recs = read_jsonl(proc_dir / "val.jsonl")
    test_recs = read_jsonl(proc_dir / "test.jsonl")
    test_masked_recs = read_jsonl(proc_dir / "test_masked.jsonl")
    ood_recs = read_jsonl(proc_dir / "ood_test.jsonl") if (proc_dir / "ood_test.jsonl").exists() else []

    mcfg = cfg["models"]["macbert"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"🚀 开始 V3 双池化微调中型模型：{mcfg['model_id']} | 设备：{device} | "
        f"lr={mcfg['lr']} | label_smoothing={mcfg.get('label_smoothing', 0.05)}"
    )

    model, tokenizer, hf_config, summary = _fit_macbert(
        train_recs=train_recs,
        val_recs=val_recs,
        model_id=mcfg["model_id"],
        max_len=int(mcfg["max_len"]),
        batch_size=int(mcfg["batch_size"]),
        grad_accum=int(mcfg["grad_accum"]),
        lr=float(mcfg["lr"]),
        weight_decay=float(mcfg["weight_decay"]),
        warmup_ratio=float(mcfg["warmup_ratio"]),
        epochs=int(mcfg["epochs"]),
        device=device,
        label_smoothing=float(mcfg.get("label_smoothing", 0.05)),
        dropout=float(mcfg.get("dropout", 0.2)),
    )

    # 保存完整离线权重（config + tokenizer + model_v3.pt）
    hf_config.save_pretrained(ckpt_dir)
    tokenizer.save_pretrained(ckpt_dir)
    torch.save(model.state_dict(), ckpt_dir / "model_v3.pt")
    meta = {
        "model_key": "macbert_large",
        "display_name": "MacBERT-Large (325M)",
        "arch": "dual_pool_v3",
        "base_model": mcfg["model_id"],
        "hidden_size": int(hf_config.hidden_size),
        "dropout": float(mcfg.get("dropout", 0.2)),
        "max_len": int(mcfg["max_len"]),
        "param_count": summary["param_count"],
        "train_seconds": summary["train_seconds"],
        "best_val_macro_f1": summary["best_val_macro_f1"],
        "history": summary["history"],
    }
    with open(ckpt_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    test_preds, latency_ms = predict_hf_records(
        model, tokenizer, test_recs, int(mcfg["max_len"]), int(mcfg["batch_size"]) * 2, device, use_bf16
    )
    masked_preds, _ = predict_hf_records(
        model, tokenizer, test_masked_recs, int(mcfg["max_len"]), int(mcfg["batch_size"]) * 2, device, use_bf16
    )
    ood_preds, _ = (
        predict_hf_records(model, tokenizer, ood_recs, int(mcfg["max_len"]), int(mcfg["batch_size"]) * 2, device, use_bf16)
        if ood_recs
        else ([], 0.0)
    )

    payload = {
        "model_key": "macbert_large",
        "display_name": "MacBERT-Large",
        "arch": "dual_pool_v3",
        "param_count": summary["param_count"],
        "train_seconds": summary["train_seconds"],
        "avg_infer_ms": latency_ms,
        "best_val_macro_f1": summary["best_val_macro_f1"],
        "test_preds": test_preds,
        "test_masked_preds": masked_preds,
        "ood_preds": ood_preds,
    }
    with open(metrics_dir / "preds_macbert_large.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    acc = accuracy_score([p["label"] for p in test_preds], [p["pred"] for p in test_preds])
    mf1 = f1_score([p["label"] for p in test_preds], [p["pred"] for p in test_preds], average="macro")
    print(
        f"✅ MacBERT-Large (V3 双池化) 微调完成！参数量={summary['param_count']/1e6:.1f}M | "
        f"Test Acc={acc:.4f} | Test Macro-F1={mf1:.4f} | 单条耗时={latency_ms:.2f}ms"
    )

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return payload


def run_five_fold_full_book_scan(config_path: str | Path | None = None, epochs: int = 3) -> Dict[str, Any]:
    """按章回分层 5 折交叉验证（严格内部验证零窥探），为《红楼梦》全部 120 回产出无泄漏 OOF 文风评分。"""
    cfg = load_config(config_path)
    seed = int(cfg["project"]["seed"])
    seed_everything(seed)

    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)
    mcfg = cfg["models"]["macbert"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    # 排除滑窗增广重复项，仅保留原始无重叠样本参与 5 折划分
    raw_all = (
        read_jsonl(proc_dir / "train.jsonl")
        + read_jsonl(proc_dir / "val.jsonl")
        + read_jsonl(proc_dir / "test.jsonl")
    )
    all_recs = [r for r in raw_all if r.get("prompt_mode") != "sliding_window_aug"]

    chapters = np.arange(1, 121)
    ch_labels = np.array([0 if c <= 80 else 1 for c in chapters])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    oof_original_preds: List[Dict[str, Any]] = []
    for fold_idx, (tr_idx, te_idx) in enumerate(skf.split(chapters, ch_labels), start=1):
        te_ch_set = set(chapters[te_idx].tolist())
        tr_chs = chapters[tr_idx]
        tr_ch_lbls = ch_labels[tr_idx]
        rng = np.random.default_rng(seed + fold_idx)
        val_front = set(rng.choice(tr_chs[tr_ch_lbls == 0], size=8, replace=False).tolist())
        val_back = set(rng.choice(tr_chs[tr_ch_lbls == 1], size=4, replace=False).tolist())
        in_val_set = val_front | val_back

        tr_fold = [r for r in all_recs if int(r["chapter"]) not in te_ch_set and int(r["chapter"]) not in in_val_set]
        in_val_fold = [r for r in all_recs if int(r["chapter"]) in in_val_set]
        te_orig = [r for r in all_recs if int(r["chapter"]) in te_ch_set and int(r["label"]) in (0, 1)]
        print(
            f"🔄 [5折全书扫描] 第 {fold_idx}/5 折 | 测试章回={len(te_ch_set)} 回 | "
            f"训练={len(tr_fold)} | 内部验证={len(in_val_fold)}"
        )

        model, tokenizer, _, _ = _fit_macbert(
            train_recs=tr_fold,
            val_recs=in_val_fold,
            model_id=mcfg["model_id"],
            max_len=int(mcfg["max_len"]),
            batch_size=int(mcfg["batch_size"]),
            grad_accum=int(mcfg["grad_accum"]),
            lr=float(mcfg["lr"]),
            weight_decay=float(mcfg["weight_decay"]),
            warmup_ratio=float(mcfg["warmup_ratio"]),
            epochs=epochs,
            device=device,
            label_smoothing=float(mcfg.get("label_smoothing", 0.05)),
            dropout=float(mcfg.get("dropout", 0.2)),
        )
        preds_fold, _ = predict_hf_records(
            model, tokenizer, te_orig, int(mcfg["max_len"]), int(mcfg["batch_size"]) * 2, device, use_bf16
        )
        oof_original_preds.extend(preds_fold)
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out = {"model": mcfg["model_id"], "arch": "dual_pool_v3", "n_splits": 5, "oof_original_preds": oof_original_preds}
    out_file = metrics_dir / "macbert_5fold_all120.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"🎉 5 折全书 120 回无泄漏扫描完成 -> {out_file}")
    return out


class MacBERTPredictor:
    """供 FastAPI 后端与压力测试实时调用的 MacBERT-Large 推理封装（兼容 V3 双池化与旧版权重）。"""

    def __init__(self, ckpt_dir: str | Path, device: str | None = None) -> None:
        self.ckpt_dir = Path(ckpt_dir)
        with open(self.ckpt_dir / "meta.json", "r", encoding="utf-8") as f:
            self.meta = json.load(f)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.use_bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        self.tokenizer = AutoTokenizer.from_pretrained(self.ckpt_dir)
        self.max_len = int(self.meta.get("max_len", 512))

        if self.meta.get("arch") == "dual_pool_v3" and (self.ckpt_dir / "model_v3.pt").exists():
            hf_cfg = AutoConfig.from_pretrained(self.ckpt_dir)
            encoder = AutoModel.from_config(hf_cfg)
            self.model: nn.Module = MacBERTDualPoolClassifier(
                encoder=encoder,
                hidden_size=int(self.meta.get("hidden_size", hf_cfg.hidden_size)),
                num_labels=3,
                dropout=float(self.meta.get("dropout", 0.2)),
            ).to(self.device)
            state = torch.load(self.ckpt_dir / "model_v3.pt", map_location=self.device, weights_only=True)
            self.model.load_state_dict(state)
        else:
            self.model = AutoModelForSequenceClassification.from_pretrained(self.ckpt_dir).to(self.device)

        self.model.eval()

    @torch.inference_mode()
    def predict(self, text: str) -> Dict[str, Any]:
        t0 = time.perf_counter()
        cleaned = clean_text(text)
        enc = self.tokenizer(
            cleaned,
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt",
        ).to(self.device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
            logits = self.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
            if hasattr(logits, "logits"):
                logits = logits.logits
        probs = F.softmax(logits.float(), dim=-1)[0].cpu().tolist()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "model_key": "macbert_large",
            "display_name": "MacBERT-Large (325M)",
            "pred": int(np.argmax(probs)),
            "probs": [round(float(v), 6) for v in probs],
            "latency_ms": round(elapsed_ms, 2),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="微调并评估 MacBERT-Large (V3 双池化) 模型")
    parser.add_argument("--config", type=str, default=None, help="配置文件路径")
    parser.add_argument("--five_fold", action="store_true", help="运行可选 5 折全书 120 回无泄漏扫描")
    args = parser.parse_args()
    if args.five_fold:
        run_five_fold_full_book_scan(config_path=args.config)
    else:
        train_and_evaluate_macbert(config_path=args.config)


if __name__ == "__main__":
    main()
