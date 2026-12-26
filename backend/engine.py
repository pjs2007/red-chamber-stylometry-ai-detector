"""多尺度模型统一推理引擎（严格区分真实实时推理、历史盲测回放与未加载不可用状态，杜绝启发式模拟混入）。"""

from __future__ import annotations

import copy
import json
import os
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from src.data.clean_utils import CharacterNameMasker, clean_text
from src.utils import load_config, read_jsonl, resolve_path


class ServerBusyError(RuntimeError):
    """并发排队请求超过阈值时抛出，提示前端稍后重试以防显存溢出。"""


MODEL_DISPLAY = {
    "textcnn": "TextCNN (~3M)",
    "macbert_large": "MacBERT-Large (325M)",
    "qwen25_7b_lora": "Qwen2.5-7B-LoRA (7.6B)",
}

BASE_ENSEMBLE_WEIGHTS = {
    "textcnn": 0.15,
    "macbert_large": 0.35,
    "qwen25_7b_lora": 0.50,
}


class MultiModelEngine:
    """统一管理 TextCNN、MacBERT-Large 与 Qwen2.5-7B-LoRA 的加载、真实推理与历史实验回放。"""

    def __init__(self, config_path: str | Path | None = None, mode: str | None = None) -> None:
        self.cfg = load_config(config_path)
        self.label_names: Dict[int, str] = {int(k): v for k, v in self.cfg["data"]["label_names"].items()}
        self.ckpt_root = resolve_path(self.cfg["paths"]["checkpoints_dir"])
        self.metrics_dir = resolve_path(self.cfg["paths"]["metrics_dir"])
        self.masker = CharacterNameMasker(
            resolve_path(self.cfg["paths"]["lexicon"]),
            mask_token=self.cfg["data"]["ablation"]["mask_token"],
        )

        requested = (mode or os.environ.get("INFERENCE_MODE") or self.cfg["serving"]["default_mode"]).lower()
        self.mode = self._resolve_mode(requested)
        self.predictors: Dict[str, Any] = {}
        self.model_status: Dict[str, str] = {}
        self.model_unavailable_reason: Dict[str, str] = {}
        self.cached_preds: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self.sample_id_to_clean_text: Dict[str, str] = {}
        self.clean_text_to_sample_id: Dict[str, str] = {}

        # 高并发保护：GPU 串行推理锁 + 排队背压信号量 + 512 条线程安全 LRU 结果缓存
        self._infer_lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._max_queue = max(4, int(os.environ.get("MAX_CONCURRENT_QUEUE", "48")))
        self._queue_sem = threading.BoundedSemaphore(value=self._max_queue)
        self._lru_maxsize = max(32, int(os.environ.get("PREDICT_LRU_MAXSIZE", "512")))
        self._lru_cache: "OrderedDict[tuple, Dict[str, Any]]" = OrderedDict()
        self._stats = {"total_calls": 0, "cache_hits": 0, "live_gpu_calls": 0, "rejected_busy": 0}

        self._load_cached_predictions()
        self._load_models()

    def _resolve_mode(self, requested: str) -> str:
        if requested in ("a100_live", "local_hybrid", "demo_replay"):
            return requested
        try:
            import torch

            if torch.cuda.is_available():
                vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                if vram_gb >= 18.0 and (self.ckpt_root / "qwen25_7b_lora" / "adapter_model.safetensors").exists():
                    return "a100_live"
        except Exception:
            pass
        has_local_weights = (
            (self.ckpt_root / "textcnn" / "model.pt").exists()
            or (self.ckpt_root / "macbert_large" / "model_v3.pt").exists()
            or (self.ckpt_root / "macbert_large" / "model.safetensors").exists()
        )
        if has_local_weights:
            return "local_hybrid"
        return "demo_replay"

    def _load_cached_predictions(self) -> None:
        """加载正式盲测集保存的真实历史预测结果，并建立文本精确索引以供历史实验回放。"""
        for key in MODEL_DISPLAY:
            fp = self.metrics_dir / f"preds_{key}.json"
            mapping: Dict[str, Dict[str, Any]] = {}
            if fp.exists():
                try:
                    data = json.loads(fp.read_text(encoding="utf-8"))
                    for rec in data.get("test_preds", []):
                        mapping[rec["id"]] = rec
                    for rec in data.get("test_masked_preds", []):
                        mapping[f"{rec['id']}__masked"] = rec
                    for rec in data.get("ood_preds", []):
                        mapping[rec["id"]] = rec
                except Exception:
                    pass
            self.cached_preds[key] = mapping

        # 建立盲测集 & OOD 集精确清洗文本映射，防止编辑后的新文本误命中历史缓存
        proc_dir = resolve_path(self.cfg["paths"]["processed_dir"])
        for fname in ("test.jsonl", "ood_test.jsonl"):
            fp = proc_dir / fname
            if not fp.exists():
                continue
            try:
                for rec in read_jsonl(fp):
                    sid = str(rec.get("id", "")).strip()
                    txt = clean_text(str(rec.get("text", "")))
                    if sid and txt:
                        self.sample_id_to_clean_text[sid] = txt
                        self.clean_text_to_sample_id[txt] = sid
            except Exception:
                pass

    def _mark_unloaded(self, key: str, reason: str) -> None:
        self.model_unavailable_reason[key] = reason
        if self.cached_preds.get(key):
            self.model_status[key] = "replay_only"
        else:
            self.model_status[key] = "unavailable"

    def _load_models(self) -> None:
        if self.mode == "demo_replay":
            for k in MODEL_DISPLAY:
                self._mark_unloaded(k, "当前为纯历史回放模式（demo_replay），未加载本地权重")
            return

        # 1. TextCNN（极轻量，live / hybrid 均直接加载）
        t_dir = self.ckpt_root / "textcnn"
        if (t_dir / "model.pt").exists():
            try:
                from src.models.textcnn import TextCNNPredictor

                self.predictors["textcnn"] = TextCNNPredictor(t_dir)
                self.model_status["textcnn"] = "live"
            except Exception as exc:
                self._mark_unloaded("textcnn", f"TextCNN 加载失败：{exc.__class__.__name__}")
        else:
            self._mark_unloaded("textcnn", "未检测到本地权重 checkpoints/textcnn/model.pt")

        # 2. MacBERT-Large
        m_dir = self.ckpt_root / "macbert_large"
        has_macbert_weights = (m_dir / "model_v3.pt").exists() or (m_dir / "model.safetensors").exists() or (m_dir / "pytorch_model.bin").exists()
        load_macbert = self.mode == "a100_live" or (
            self.mode == "local_hybrid" and os.environ.get("LOAD_LOCAL_MACBERT", "1") == "1"
        )
        if load_macbert and has_macbert_weights:
            try:
                from src.models.train_macbert import MacBERTPredictor

                self.predictors["macbert_large"] = MacBERTPredictor(m_dir)
                self.model_status["macbert_large"] = "live"
            except Exception as exc:
                self._mark_unloaded("macbert_large", f"MacBERT-Large 加载失败：{exc.__class__.__name__}")
        else:
            reason = (
                "本地模式已关闭 MacBERT 加载（LOAD_LOCAL_MACBERT=0）"
                if not load_macbert
                else "未检测到本地权重 checkpoints/macbert_large/model_v3.pt（可从 Releases 下载）"
            )
            self._mark_unloaded("macbert_large", reason)

        # 3. Qwen2.5-7B-LoRA（A100 实时加载；本地模式默认不加载 7B 大模型，仅支持盲测样例历史回放）
        q_dir = self.ckpt_root / "qwen25_7b_lora"
        has_qwen_weights = (q_dir / "adapter_model.safetensors").exists() or (q_dir / "adapter_model.bin").exists()
        if self.mode == "a100_live" and has_qwen_weights:
            try:
                from src.models.train_qwen_lora import QwenLoRAPredictor

                self.predictors["qwen25_7b_lora"] = QwenLoRAPredictor(q_dir)
                self.model_status["qwen25_7b_lora"] = "live"
            except Exception as exc:
                self._mark_unloaded("qwen25_7b_lora", f"Qwen2.5-7B-LoRA 加载失败：{exc.__class__.__name__}")
        else:
            reason = (
                "本地轻薄本模式默认不加载 7.15B 大模型（需 ≥18GB 显存的 A100 环境实时推理；盲测样例可回放历史结果）"
                if self.mode != "a100_live"
                else "未检测到 LoRA 权重 checkpoints/qwen25_7b_lora/adapter_model.safetensors"
            )
            self._mark_unloaded("qwen25_7b_lora", reason)

    def _resolve_verified_sample_id(self, cleaned_text: str, requested_sample_id: str | None) -> str | None:
        """仅当文本与历史盲测样本严格一致时才允许命中历史回放缓存，杜绝修改后文本或伪造后缀 ID 误命中旧缓存。"""
        if requested_sample_id and "__masked" not in requested_sample_id:
            expected = self.sample_id_to_clean_text.get(requested_sample_id)
            if expected is not None and expected == cleaned_text:
                return requested_sample_id
        return self.clean_text_to_sample_id.get(cleaned_text)

    def _lookup_cached_or_unavailable(
        self,
        model_key: str,
        cleaned_text: str,
        sample_id: str | None = None,
        mask_names: bool = False,
    ) -> Dict[str, Any]:
        """未加载模型绝不使用启发式伪造概率：仅允许精确命中真实历史盲测回放，否则明确返回不可用。"""
        t0 = time.perf_counter()
        verified_id = self._resolve_verified_sample_id(cleaned_text, sample_id)
        cache_key = f"{verified_id}__masked" if (verified_id and mask_names) else verified_id

        if cache_key and cache_key in self.cached_preds.get(model_key, {}):
            hit = self.cached_preds[model_key][cache_key]
            probs = [float(x) for x in hit["probs"]]
            pred = int(hit["pred"])
            return {
                "available": True,
                "model_key": model_key,
                "display_name": MODEL_DISPLAY[model_key],
                "pred": pred,
                "pred_label": self.label_names[pred],
                "probs": [round(x, 6) for x in probs],
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "source": "cached_blind_test",
                "matched_sample_id": verified_id,
                "reason": None,
            }

        reason = self.model_unavailable_reason.get(model_key, "模型未加载")
        if self.cached_preds.get(model_key):
            reason = f"{reason}；当前输入为自由文本，未命中盲测缓存"
        return {
            "available": False,
            "model_key": model_key,
            "display_name": MODEL_DISPLAY[model_key],
            "pred": None,
            "pred_label": "不可用（未加载）",
            "probs": None,
            "latency_ms": 0.0,
            "source": "unavailable",
            "matched_sample_id": None,
            "reason": reason,
        }

    def predict_all(
        self,
        text: str,
        mask_names: bool = False,
        sample_id: str | None = None,
    ) -> Dict[str, Any]:
        """对输入文本执行多模型推理：线程安全 LRU 缓存 + GPU 并发锁 + 仅对实际可用模型重归一化权重。"""
        t_total = time.perf_counter()
        cleaned = clean_text(text)
        verified_id = self._resolve_verified_sample_id(cleaned, sample_id)
        lru_key = (cleaned, bool(mask_names), verified_id)

        # 1. 高并发快速通道：命中 LRU 缓存直接返回（<0.5ms，零 GPU 负载）
        with self._cache_lock:
            self._stats["total_calls"] += 1
            cached_resp = self._lru_cache.get(lru_key)
            if cached_resp is not None:
                self._lru_cache.move_to_end(lru_key)
                self._stats["cache_hits"] += 1
                hit_copy = copy.deepcopy(cached_resp)
                hit_copy["cache_hit"] = True
                hit_copy["total_latency_ms"] = round((time.perf_counter() - t_total) * 1000.0, 2)
                return hit_copy

        mask_count = 0
        infer_text = cleaned
        if mask_names:
            infer_text, mask_count = self.masker.mask(cleaned)

        # 2. 排队背压控制：防止 120 人同时点击导致显存 OOM 或线程堆积
        acquired_queue = self._queue_sem.acquire(blocking=False)
        if not acquired_queue:
            with self._cache_lock:
                self._stats["rejected_busy"] += 1
            raise ServerBusyError("当前体验人数较多，推理队列已满，请 2 秒后重试。")

        try:
            results: Dict[str, Dict[str, Any]] = {}
            need_live_gpu = any(key in self.predictors for key in MODEL_DISPLAY)

            if need_live_gpu:
                # 严格串行化 GPU 前向计算 + 双重检查锁定（Double-Checked Locking），消除高并发缓存击穿
                with self._infer_lock:
                    with self._cache_lock:
                        cached_again = self._lru_cache.get(lru_key)
                        if cached_again is not None:
                            self._lru_cache.move_to_end(lru_key)
                            self._stats["cache_hits"] += 1
                            hit_copy = copy.deepcopy(cached_again)
                            hit_copy["cache_hit"] = True
                            hit_copy["total_latency_ms"] = round((time.perf_counter() - t_total) * 1000.0, 2)
                            return hit_copy
                        self._stats["live_gpu_calls"] += 1

                    for key in MODEL_DISPLAY:
                        if key in self.predictors:
                            res = self.predictors[key].predict(infer_text)
                            res["available"] = True
                            res["pred_label"] = self.label_names[int(res["pred"])]
                            res["source"] = "live_model"
                            res["matched_sample_id"] = None
                            res["reason"] = None
                            results[key] = res
                        else:
                            results[key] = self._lookup_cached_or_unavailable(
                                key,
                                cleaned_text=cleaned,
                                sample_id=verified_id,
                                mask_names=mask_names,
                            )

                    # 在释放 _infer_lock 前提前写入有效结果，使紧随排队的同文本请求立刻命中缓存
                    payload = self._assemble_and_cache_payload(
                        results=results,
                        lru_key=lru_key,
                        cleaned=cleaned,
                        infer_text=infer_text,
                        mask_names=mask_names,
                        mask_count=mask_count,
                        t_total=t_total,
                    )
                    return payload
            else:
                for key in MODEL_DISPLAY:
                    results[key] = self._lookup_cached_or_unavailable(
                        key,
                        cleaned_text=cleaned,
                        sample_id=verified_id,
                        mask_names=mask_names,
                    )
                return self._assemble_and_cache_payload(
                    results=results,
                    lru_key=lru_key,
                    cleaned=cleaned,
                    infer_text=infer_text,
                    mask_names=mask_names,
                    mask_count=mask_count,
                    t_total=t_total,
                )
        finally:
            self._queue_sem.release()

    def _assemble_and_cache_payload(
        self,
        results: Dict[str, Dict[str, Any]],
        lru_key: tuple,
        cleaned: str,
        infer_text: str,
        mask_names: bool,
        mask_count: int,
        t_total: float,
    ) -> Dict[str, Any]:
        # 仅对真实可用模型（实时推理或精确命中历史盲测回放）重新归一化权重
        active_keys = [k for k in MODEL_DISPLAY if results[k]["available"] and results[k]["probs"] is not None]
        live_keys = [k for k in active_keys if results[k]["source"] == "live_model"]
        replay_keys = [k for k in active_keys if results[k]["source"] == "cached_blind_test"]

        effective_weights: Dict[str, float] = {}
        if active_keys:
            total_w = sum(BASE_ENSEMBLE_WEIGHTS[k] for k in active_keys)
            avg_probs = np.zeros(3, dtype=np.float64)
            for k in active_keys:
                norm_w = BASE_ENSEMBLE_WEIGHTS[k] / total_w
                effective_weights[k] = round(norm_w, 4)
                avg_probs += norm_w * np.array(results[k]["probs"], dtype=np.float64)
            avg_probs /= max(float(avg_probs.sum()), 1e-12)
            consensus_pred: int | None = int(np.argmax(avg_probs))
            consensus_label = self.label_names[consensus_pred]
            consensus_probs: List[float] | None = [round(float(x), 6) for x in avg_probs]
            if live_keys and not replay_keys:
                prediction_mode = "live_inference"
            elif replay_keys and not live_keys:
                prediction_mode = "historical_replay"
            else:
                prediction_mode = "hybrid_live_and_replay"
        else:
            consensus_pred = None
            consensus_label = "无可用模型"
            consensus_probs = None
            prediction_mode = "unavailable"

        payload = {
            "runtime_mode": self.mode,
            "prediction_mode": prediction_mode,
            "cache_hit": False,
            "active_models": active_keys,
            "live_models": live_keys,
            "replay_models": replay_keys,
            "effective_weights": effective_weights,
            "cleaned_chars": len(cleaned),
            "mask_names": mask_names,
            "mask_count": mask_count,
            "processed_preview": infer_text[:180] + ("……" if len(infer_text) > 180 else ""),
            "consensus_pred": consensus_pred,
            "consensus_label": consensus_label,
            "consensus_probs": consensus_probs,
            "total_latency_ms": round((time.perf_counter() - t_total) * 1000.0, 2),
            "models": results,
        }

        with self._cache_lock:
            self._lru_cache[lru_key] = copy.deepcopy(payload)
            self._lru_cache.move_to_end(lru_key)
            while len(self._lru_cache) > self._lru_maxsize:
                self._lru_cache.popitem(last=False)

        return payload

    def health_info(self) -> Dict[str, Any]:
        with self._cache_lock:
            total = self._stats["total_calls"]
            hits = self._stats["cache_hits"]
            stats_copy = dict(self._stats)
            stats_copy["lru_cache_entries"] = len(self._lru_cache)
            stats_copy["cache_hit_rate"] = round(hits / total, 4) if total > 0 else 0.0
        return {
            "status": "ok",
            "runtime_mode": self.mode,
            "models": self.model_status,
            "unavailable_reasons": self.model_unavailable_reason,
            "base_weights": BASE_ENSEMBLE_WEIGHTS,
            "label_names": self.label_names,
            "concurrency": {
                "max_queue": self._max_queue,
                "lru_maxsize": self._lru_maxsize,
                **stats_copy,
            },
        }
