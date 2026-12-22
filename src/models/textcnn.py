"""基线模型：字符级多尺度 TextCNN（约 2.5–3.2M 参数）训练、超参对比与推理模块。"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from src.data.clean_utils import clean_text
from src.utils import load_config, read_jsonl, resolve_path, seed_everything


class CharVocab:
    """基于训练语料构建的字符词表。"""

    PAD = "<PAD>"
    UNK = "<UNK>"

    def __init__(self, char_to_idx: Dict[str, int]) -> None:
        self.char_to_idx = char_to_idx
        self.pad_id = char_to_idx[self.PAD]
        self.unk_id = char_to_idx[self.UNK]

    @classmethod
    def build(cls, texts: Sequence[str], max_vocab: int = 6000, min_freq: int = 1) -> "CharVocab":
        counter: Counter[str] = Counter()
        for t in texts:
            counter.update(t)
        c2i = {cls.PAD: 0, cls.UNK: 1}
        for ch, freq in counter.most_common(max_vocab - 2):
            if freq >= min_freq and ch not in c2i:
                c2i[ch] = len(c2i)
        return cls(c2i)

    def encode(self, text: str, max_len: int = 512) -> List[int]:
        ids = [self.char_to_idx.get(ch, self.unk_id) for ch in text[:max_len]]
        if len(ids) < max_len:
            ids.extend([self.pad_id] * (max_len - len(ids)))
        return ids

    def __len__(self) -> int:
        return len(self.char_to_idx)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.char_to_idx, f, ensure_ascii=False)

    @classmethod
    def load(cls, path: Path) -> "CharVocab":
        with open(path, "r", encoding="utf-8") as f:
            c2i = json.load(f)
        return cls(c2i)


class CharTextDataset(Dataset):
    def __init__(self, records: List[Dict[str, Any]], vocab: CharVocab, max_len: int = 512) -> None:
        self.records = records
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        rec = self.records[idx]
        x = torch.tensor(self.vocab.encode(rec["text"], self.max_len), dtype=torch.long)
        y = torch.tensor(int(rec["label"]), dtype=torch.long)
        return x, y


class TextCNN(nn.Module):
    """多尺度一维卷积神经网络（TextCNN）。"""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 300,
        num_filters: int = 256,
        kernel_sizes: Sequence[int] = (2, 3, 4, 5),
        num_classes: int = 3,
        dropout: float = 0.45,
        pad_idx: int = 0,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.convs = nn.ModuleList(
            [nn.Conv1d(embed_dim, num_filters, kernel_size=k) for k in kernel_sizes]
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(kernel_sizes), num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L] -> emb: [B, E, L]
        emb = self.embedding(x).transpose(1, 2)
        pooled = [F.relu(conv(emb)).max(dim=2).values for conv in self.convs]
        feat = self.dropout(torch.cat(pooled, dim=1))
        return self.fc(feat)


def compute_class_weights(records: List[Dict[str, Any]], num_classes: int = 3) -> torch.Tensor:
    counts = np.zeros(num_classes, dtype=np.float64)
    for r in records:
        counts[int(r["label"])] += 1.0
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)


@torch.inference_mode()
def predict_records(
    model: nn.Module,
    records: List[Dict[str, Any]],
    vocab: CharVocab,
    max_len: int,
    batch_size: int,
    device: torch.device,
) -> Tuple[List[Dict[str, Any]], float]:
    """批量推理并返回统一格式预测结果列表与平均单条推理耗时（ms）。"""
    model.eval()
    ds = CharTextDataset(records, vocab, max_len=max_len)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    all_probs: List[np.ndarray] = []

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for x, _ in loader:
        x = x.to(device)
        logits = model(x)
        probs = F.softmax(logits, dim=-1).cpu().numpy()
        all_probs.append(probs)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    avg_ms = elapsed_ms / max(len(records), 1)

    probs_arr = np.concatenate(all_probs, axis=0) if all_probs else np.zeros((0, 3))
    out: List[Dict[str, Any]] = []
    for rec, p in zip(records, probs_arr):
        pred = int(np.argmax(p))
        out.append(
            {
                "id": rec["id"],
                "chapter": int(rec.get("chapter", 0)),
                "label": int(rec["label"]),
                "pred": pred,
                "probs": [round(float(v), 6) for v in p],
                "test_subset": rec.get("test_subset", ""),
                "source_model": rec.get("source_model", ""),
                "char_len": int(rec.get("char_len", len(rec["text"]))),
            }
        )
    return out, round(avg_ms, 3)


def _train_single_variant(
    train_recs: List[Dict[str, Any]],
    val_recs: List[Dict[str, Any]],
    vocab: CharVocab,
    embed_dim: int,
    num_filters: int,
    kernel_sizes: Sequence[int],
    dropout: float,
    max_len: int,
    batch_size: int,
    lr: float,
    epochs: int,
    patience: int,
    device: torch.device,
) -> Tuple[TextCNN, Dict[str, Any]]:
    from sklearn.metrics import accuracy_score, f1_score

    train_ds = CharTextDataset(train_recs, vocab, max_len=max_len)
    val_ds = CharTextDataset(val_recs, vocab, max_len=max_len)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = TextCNN(
        vocab_size=len(vocab),
        embed_dim=embed_dim,
        num_filters=num_filters,
        kernel_sizes=kernel_sizes,
        num_classes=3,
        dropout=dropout,
        pad_idx=vocab.pad_id,
    ).to(device)

    class_weights = compute_class_weights(train_recs, num_classes=3).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )

    best_val_f1 = -1.0
    best_state = None
    no_improve = 0
    history: List[Dict[str, float]] = []

    t_start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            total_loss += loss.item() * len(y)
        train_loss = total_loss / max(len(train_recs), 1)

        model.eval()
        y_true, y_pred = [], []
        with torch.inference_mode():
            for x, y in val_loader:
                preds = model(x.to(device)).argmax(dim=-1).cpu().tolist()
                y_pred.extend(preds)
                y_true.extend(y.tolist())
        val_acc = accuracy_score(y_true, y_pred)
        val_f1 = f1_score(y_true, y_pred, average="macro")
        scheduler.step(val_f1)
        history.append({"epoch": epoch, "train_loss": round(train_loss, 4), "val_acc": round(val_acc, 4), "val_macro_f1": round(val_f1, 4)})

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    train_seconds = round(time.perf_counter() - t_start, 2)
    if best_state is not None:
        model.load_state_dict(best_state)
    param_count = sum(p.numel() for p in model.parameters())
    summary = {
        "kernel_sizes": list(kernel_sizes),
        "num_filters": num_filters,
        "embed_dim": embed_dim,
        "param_count": param_count,
        "best_val_macro_f1": round(best_val_f1, 4),
        "train_seconds": train_seconds,
        "epochs_ran": len(history),
        "history": history,
    }
    return model, summary


def train_and_evaluate_textcnn(
    config_path: str | Path | None = None,
    run_hparam_study: bool = True,
) -> Dict[str, Any]:
    """训练 TextCNN 主模型（及可选超参对比实验）并导出测试集预测。"""
    from sklearn.metrics import accuracy_score, f1_score

    cfg = load_config(config_path)
    seed_everything(int(cfg["project"]["seed"]))

    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    ckpt_dir = resolve_path(cfg["paths"]["checkpoints_dir"]) / "textcnn"
    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    train_recs = read_jsonl(proc_dir / "train.jsonl")
    val_recs = read_jsonl(proc_dir / "val.jsonl")
    test_recs = read_jsonl(proc_dir / "test.jsonl")
    test_masked_recs = read_jsonl(proc_dir / "test_masked.jsonl")
    ood_recs = read_jsonl(proc_dir / "ood_test.jsonl") if (proc_dir / "ood_test.jsonl").exists() else []

    mcfg = cfg["models"]["textcnn"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab = CharVocab.build([r["text"] for r in train_recs])
    print(f"🚀 开始训练 TextCNN 基线模型 | 设备：{device} | 字符词表大小：{len(vocab)}")

    # 1. 可选：多组卷积核超参对比实验（供报告第三部分引用）
    hparam_results: List[Dict[str, Any]] = []
    if run_hparam_study and mcfg.get("hparam_variants"):
        for variant in mcfg["hparam_variants"]:
            seed_everything(int(cfg["project"]["seed"]))
            v_model, v_sum = _train_single_variant(
                train_recs=train_recs,
                val_recs=val_recs,
                vocab=vocab,
                embed_dim=int(mcfg["embed_dim"]),
                num_filters=int(variant["num_filters"]),
                kernel_sizes=variant["kernel_sizes"],
                dropout=float(mcfg["dropout"]),
                max_len=int(mcfg["max_len"]),
                batch_size=int(mcfg["batch_size"]),
                lr=float(mcfg["lr"]),
                epochs=int(mcfg["epochs"]),
                patience=int(mcfg["patience"]),
                device=device,
            )
            preds_tmp, _ = predict_records(
                v_model, test_recs, vocab, int(mcfg["max_len"]), int(mcfg["batch_size"]), device
            )
            test_f1 = f1_score([r["label"] for r in preds_tmp], [r["pred"] for r in preds_tmp], average="macro")
            v_sum["name"] = variant["name"]
            v_sum["test_macro_f1"] = round(float(test_f1), 4)
            hparam_results.append(v_sum)
            print(
                f"   [超参对照] {variant['name']}: 参数={v_sum['param_count']/1e6:.2f}M | "
                f"Val Macro-F1={v_sum['best_val_macro_f1']:.4f} | Test Macro-F1={v_sum['test_macro_f1']:.4f}"
            )
        with open(metrics_dir / "textcnn_hparam_comparison.json", "w", encoding="utf-8") as f:
            json.dump(hparam_results, f, ensure_ascii=False, indent=2)

    # 2. 训练并保存正式主模型
    seed_everything(int(cfg["project"]["seed"]))
    model, summary = _train_single_variant(
        train_recs=train_recs,
        val_recs=val_recs,
        vocab=vocab,
        embed_dim=int(mcfg["embed_dim"]),
        num_filters=int(mcfg["num_filters"]),
        kernel_sizes=mcfg["kernel_sizes"],
        dropout=float(mcfg["dropout"]),
        max_len=int(mcfg["max_len"]),
        batch_size=int(mcfg["batch_size"]),
        lr=float(mcfg["lr"]),
        epochs=int(mcfg["epochs"]),
        patience=int(mcfg["patience"]),
        device=device,
    )

    vocab.save(ckpt_dir / "vocab.json")
    torch.save(model.state_dict(), ckpt_dir / "model.pt")
    meta = {
        "model_key": "textcnn",
        "display_name": "TextCNN (~3M)",
        "vocab_size": len(vocab),
        "embed_dim": int(mcfg["embed_dim"]),
        "num_filters": int(mcfg["num_filters"]),
        "kernel_sizes": list(mcfg["kernel_sizes"]),
        "dropout": float(mcfg["dropout"]),
        "max_len": int(mcfg["max_len"]),
        "param_count": summary["param_count"],
        "train_seconds": summary["train_seconds"],
        "best_val_macro_f1": summary["best_val_macro_f1"],
    }
    with open(ckpt_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    test_preds, latency_ms = predict_records(
        model, test_recs, vocab, int(mcfg["max_len"]), int(mcfg["batch_size"]), device
    )
    masked_preds, _ = predict_records(
        model, test_masked_recs, vocab, int(mcfg["max_len"]), int(mcfg["batch_size"]), device
    )
    ood_preds, _ = (
        predict_records(model, ood_recs, vocab, int(mcfg["max_len"]), int(mcfg["batch_size"]), device)
        if ood_recs
        else ([], 0.0)
    )

    payload = {
        "model_key": "textcnn",
        "display_name": "TextCNN",
        "param_count": summary["param_count"],
        "train_seconds": summary["train_seconds"],
        "avg_infer_ms": latency_ms,
        "best_val_macro_f1": summary["best_val_macro_f1"],
        "test_preds": test_preds,
        "test_masked_preds": masked_preds,
        "ood_preds": ood_preds,
    }
    with open(metrics_dir / "preds_textcnn.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    acc = accuracy_score([p["label"] for p in test_preds], [p["pred"] for p in test_preds])
    mf1 = f1_score([p["label"] for p in test_preds], [p["pred"] for p in test_preds], average="macro")
    print(
        f"✅ TextCNN 训练评估完成！参数量={summary['param_count']/1e6:.2f}M | "
        f"Test Acc={acc:.4f} | Test Macro-F1={mf1:.4f} | 单条耗时={latency_ms:.2f}ms"
    )
    return payload


class TextCNNPredictor:
    """供 FastAPI 后端实时调用的 TextCNN 推理封装。"""

    def __init__(self, ckpt_dir: str | Path, device: str | None = None) -> None:
        self.ckpt_dir = Path(ckpt_dir)
        with open(self.ckpt_dir / "meta.json", "r", encoding="utf-8") as f:
            self.meta = json.load(f)
        self.vocab = CharVocab.load(self.ckpt_dir / "vocab.json")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = TextCNN(
            vocab_size=self.meta["vocab_size"],
            embed_dim=self.meta["embed_dim"],
            num_filters=self.meta["num_filters"],
            kernel_sizes=self.meta["kernel_sizes"],
            num_classes=3,
            dropout=self.meta["dropout"],
            pad_idx=self.vocab.pad_id,
        ).to(self.device)
        state = torch.load(self.ckpt_dir / "model.pt", map_location=self.device, weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval()
        self.max_len = int(self.meta.get("max_len", 512))

    @torch.inference_mode()
    def predict(self, text: str) -> Dict[str, Any]:
        t0 = time.perf_counter()
        cleaned = clean_text(text)
        x = torch.tensor([self.vocab.encode(cleaned, self.max_len)], dtype=torch.long, device=self.device)
        probs = F.softmax(self.model(x), dim=-1)[0].cpu().tolist()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        pred = int(np.argmax(probs))
        return {
            "model_key": "textcnn",
            "display_name": "TextCNN (~3M)",
            "pred": pred,
            "probs": [round(float(v), 6) for v in probs],
            "latency_ms": round(elapsed_ms, 2),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="训练并评估字符级多尺度 TextCNN 模型")
    parser.add_argument("--config", type=str, default=None, help="配置文件路径")
    parser.add_argument("--skip_hparam", action="store_true", help="跳过超参对比实验")
    args = parser.parse_args()
    train_and_evaluate_textcnn(config_path=args.config, run_hparam_study=not args.skip_hparam)


if __name__ == "__main__":
    main()
