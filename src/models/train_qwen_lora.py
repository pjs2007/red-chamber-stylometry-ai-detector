"""大模型微调：Qwen2.5-7B-Instruct + LoRA 序列分类（7.6B）训练与推理模块。

针对 Colab A100 40GB 优化：
  - A100 显存 >= 32GB：直接采用原生 BF16 + LoRA + Gradient Checkpointing，训练快且精度最高；
  - 若检测到显存 < 32GB（如误选 L4/T4）：自动切换 4-bit QLoRA 兜底，防止显存溢出崩盘；
  - 仅保存轻量 LoRA Adapter + 分类头（约 150 MB），不撑爆 Google Drive。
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
from peft import LoraConfig, PeftModel, TaskType, get_peft_model, prepare_model_for_kbit_training
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BitsAndBytesConfig,
    get_cosine_schedule_with_warmup,
)

from src.data.clean_utils import clean_text
from src.utils import load_config, read_jsonl, resolve_path, seed_everything


class QwenClsDataset(Dataset):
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


def _class_weights(records: List[Dict[str, Any]], num_classes: int = 3) -> torch.Tensor:
    counts = np.zeros(num_classes, dtype=np.float64)
    for r in records:
        counts[int(r["label"])] += 1.0
    counts = np.maximum(counts, 1.0)
    w = counts.sum() / (num_classes * counts)
    return torch.tensor(w, dtype=torch.float32)


def _gpu_vram_gb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.get_device_properties(0).total_memory / (1024**3)


@torch.inference_mode()
def predict_qwen_records(
    model,
    tokenizer,
    records: List[Dict[str, Any]],
    max_len: int,
    batch_size: int,
    device: torch.device,
) -> Tuple[List[Dict[str, Any]], float]:
    model.eval()
    ds = QwenClsDataset(records, tokenizer, max_len=max_len)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda"))
    all_probs: List[np.ndarray] = []

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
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


def train_and_evaluate_qwen_lora(
    config_path: str | Path | None = None,
    force_4bit: bool = False,
) -> Dict[str, Any]:
    """主入口：使用 LoRA 微调 Qwen2.5-7B-Instruct 序列分类器并保存轻量 Adapter。"""
    cfg = load_config(config_path)
    seed_everything(int(cfg["project"]["seed"]))

    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    ckpt_dir = resolve_path(cfg["paths"]["checkpoints_dir"]) / "qwen25_7b_lora"
    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    train_recs = read_jsonl(proc_dir / "train.jsonl")
    val_recs = read_jsonl(proc_dir / "val.jsonl")
    test_recs = read_jsonl(proc_dir / "test.jsonl")
    test_masked_recs = read_jsonl(proc_dir / "test_masked.jsonl")
    ood_recs = read_jsonl(proc_dir / "ood_test.jsonl") if (proc_dir / "ood_test.jsonl").exists() else []

    mcfg = cfg["models"]["qwen_lora"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vram_gb = _gpu_vram_gb()
    use_4bit = force_4bit or (0 < vram_gb < 30.0)
    base_model_id = mcfg["model_id"]
    if 0 < vram_gb < 14.0:
        print(f"⚠️ 检测到显存仅 {vram_gb:.1f}GB，自动切换兜底模型 {mcfg['fallback_model_id']} (4-bit QLoRA)...")
        base_model_id = mcfg["fallback_model_id"]

    print(
        f"🚀 开始 LoRA 微调大模型：{base_model_id} | GPU 显存={vram_gb:.1f}GB | "
        f"精度={'4-bit QLoRA' if use_4bit else 'BF16 LoRA'}"
    )

    tokenizer = AutoTokenizer.from_pretrained(base_model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    load_kwargs: Dict[str, Any] = {
        "num_labels": 3,
        "torch_dtype": torch.bfloat16,
    }
    if use_4bit:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        load_kwargs["device_map"] = "auto"

    base_model = AutoModelForSequenceClassification.from_pretrained(base_model_id, **load_kwargs)
    base_model.config.pad_token_id = tokenizer.pad_token_id
    base_model.config.use_cache = False

    if use_4bit:
        base_model = prepare_model_for_kbit_training(base_model)
    else:
        base_model = base_model.to(device)
        base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base_model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=int(mcfg["lora_r"]),
        lora_alpha=int(mcfg["lora_alpha"]),
        lora_dropout=float(mcfg["lora_dropout"]),
        target_modules=list(mcfg["target_modules"]),
        bias="none",
    )
    model = get_peft_model(base_model, lora_cfg)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"   总参数量：{total_params/1e9:.2f}B | LoRA+分类头可训练参数：{trainable_params/1e6:.2f}M ({trainable_params/total_params*100:.2f}%)")

    max_len = int(mcfg["max_len"])
    batch_size = int(mcfg["batch_size"]) if not use_4bit else max(2, int(mcfg["batch_size"]) // 2)
    grad_accum = int(mcfg["grad_accum"]) if not use_4bit else int(mcfg["grad_accum"]) * 2
    epochs = int(mcfg["epochs"])

    train_ds = QwenClsDataset(train_recs, tokenizer, max_len=max_len)
    val_ds = QwenClsDataset(val_recs, tokenizer, max_len=max_len)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    criterion = nn.CrossEntropyLoss(
        weight=_class_weights(train_recs, 3).to(device),
        label_smoothing=float(mcfg.get("label_smoothing", 0.05)),
    )
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(mcfg["lr"]),
        weight_decay=float(mcfg["weight_decay"]),
    )
    total_steps = max(1, (len(train_loader) // max(grad_accum, 1)) * epochs)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=int(total_steps * float(mcfg["warmup_ratio"])), num_training_steps=total_steps
    )

    best_f1 = -1.0
    history: List[Dict[str, float]] = []
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        running_loss = 0.0
        pbar = tqdm(train_loader, desc=f"[Qwen2.5-7B-LoRA] Epoch {epoch}/{epochs}", leave=False)
        for step, batch in enumerate(pbar, start=1):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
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
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                y_pred.extend(logits.argmax(dim=-1).cpu().tolist())
                y_true.extend(batch["labels"].tolist())

        val_acc = accuracy_score(y_true, y_pred)
        val_f1 = f1_score(y_true, y_pred, average="macro")
        history.append({"epoch": epoch, "train_loss": round(train_loss, 4), "val_acc": round(val_acc, 4), "val_macro_f1": round(val_f1, 4)})
        print(f"   Epoch {epoch}/{epochs} | loss={train_loss:.4f} | val_acc={val_acc:.4f} | val_macro_f1={val_f1:.4f}")

        if val_f1 > best_f1:
            best_f1 = val_f1
            # 实时保存最佳轻量 Adapter 至 Drive，防止断连丢档
            model.save_pretrained(ckpt_dir)
            tokenizer.save_pretrained(ckpt_dir)

    train_seconds = round(time.perf_counter() - t0, 2)

    # 重新加载最优 Adapter 做最终盲测推理（确保与保存权重 100% 一致）
    del model
    del base_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    eval_base = AutoModelForSequenceClassification.from_pretrained(base_model_id, **load_kwargs)
    eval_base.config.pad_token_id = tokenizer.pad_token_id
    if not use_4bit:
        eval_base = eval_base.to(device)
    eval_model = PeftModel.from_pretrained(eval_base, ckpt_dir)
    eval_model.eval()

    meta = {
        "model_key": "qwen25_7b_lora",
        "display_name": "Qwen2.5-7B-LoRA (7.6B)",
        "base_model": base_model_id,
        "max_len": max_len,
        "use_4bit": use_4bit,
        "lora_r": int(mcfg["lora_r"]),
        "lora_alpha": int(mcfg["lora_alpha"]),
        "param_count": total_params,
        "trainable_params": trainable_params,
        "train_seconds": train_seconds,
        "best_val_macro_f1": round(best_f1, 4),
        "history": history,
    }
    with open(ckpt_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    test_preds, latency_ms = predict_qwen_records(eval_model, tokenizer, test_recs, max_len, batch_size, device)
    masked_preds, _ = predict_qwen_records(eval_model, tokenizer, test_masked_recs, max_len, batch_size, device)
    ood_preds, _ = (
        predict_qwen_records(eval_model, tokenizer, ood_recs, max_len, batch_size, device)
        if ood_recs
        else ([], 0.0)
    )

    payload = {
        "model_key": "qwen25_7b_lora",
        "display_name": "Qwen2.5-7B-LoRA",
        "param_count": total_params,
        "trainable_params": trainable_params,
        "train_seconds": train_seconds,
        "avg_infer_ms": latency_ms,
        "best_val_macro_f1": round(best_f1, 4),
        "test_preds": test_preds,
        "test_masked_preds": masked_preds,
        "ood_preds": ood_preds,
    }
    with open(metrics_dir / "preds_qwen25_7b_lora.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    acc = accuracy_score([p["label"] for p in test_preds], [p["pred"] for p in test_preds])
    mf1 = f1_score([p["label"] for p in test_preds], [p["pred"] for p in test_preds], average="macro")
    print(
        f"✅ Qwen2.5-7B-LoRA 微调完成！参数量={total_params/1e9:.2f}B | "
        f"Test Acc={acc:.4f} | Test Macro-F1={mf1:.4f} | 单条耗时={latency_ms:.2f}ms"
    )

    del eval_model
    del eval_base
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return payload


class QwenLoRAPredictor:
    """供 FastAPI 后端（Colab A100）实时调用的 Qwen2.5-7B-LoRA 推理封装。"""

    def __init__(self, ckpt_dir: str | Path, use_4bit: bool | None = None) -> None:
        self.ckpt_dir = Path(ckpt_dir)
        with open(self.ckpt_dir / "meta.json", "r", encoding="utf-8") as f:
            self.meta = json.load(f)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        vram_gb = _gpu_vram_gb()
        auto_4bit = (0 < vram_gb < 28.0) if use_4bit is None else use_4bit
        base_model_id = self.meta["base_model"]

        self.tokenizer = AutoTokenizer.from_pretrained(self.ckpt_dir)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"

        load_kwargs: Dict[str, Any] = {"num_labels": 3, "torch_dtype": torch.bfloat16}
        if auto_4bit and self.device.type == "cuda":
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
            load_kwargs["device_map"] = "auto"

        base_model = AutoModelForSequenceClassification.from_pretrained(base_model_id, **load_kwargs)
        base_model.config.pad_token_id = self.tokenizer.pad_token_id
        if not auto_4bit:
            base_model = base_model.to(self.device)
        self.model = PeftModel.from_pretrained(base_model, self.ckpt_dir)
        self.model.eval()
        self.max_len = int(self.meta.get("max_len", 512))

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
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
            logits = self.model(**enc).logits
        probs = F.softmax(logits.float(), dim=-1)[0].cpu().tolist()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "model_key": "qwen25_7b_lora",
            "display_name": self.meta.get("display_name", "Qwen2.5-7B-LoRA (7.6B)"),
            "pred": int(np.argmax(probs)),
            "probs": [round(float(v), 6) for v in probs],
            "latency_ms": round(elapsed_ms, 2),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRA 微调并评估 Qwen2.5-7B-Instruct 序列分类器")
    parser.add_argument("--config", type=str, default=None, help="配置文件路径")
    parser.add_argument("--force_4bit", action="store_true", help="强制使用 4-bit QLoRA")
    args = parser.parse_args()
    train_and_evaluate_qwen_lora(config_path=args.config, force_4bit=args.force_4bit)


if __name__ == "__main__":
    main()
