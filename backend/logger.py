"""线程安全的结构化推理日志管理器（JSONL 持久化 + 内存环形缓冲实时展示）。"""

from __future__ import annotations

import json
import threading
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any, Deque, Dict, List


class InferenceLogger:
    """记录每次单段鉴伪或批量扫描请求的模型版本、字数、耗时与预测概率。"""

    def __init__(self, log_path: str | Path, max_memory_records: int = 500) -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._buffer: Deque[Dict[str, Any]] = deque(maxlen=max_memory_records)
        self._load_tail()

    def _load_tail(self) -> None:
        if not self.log_path.exists():
            return
        try:
            with open(self.log_path, "r", encoding="utf-8") as f:
                for line in deque(f, maxlen=self._buffer.maxlen):
                    line = line.strip()
                    if line:
                        self._buffer.append(json.loads(line))
        except Exception:
            pass

    def record(
        self,
        request_type: str,
        model_version: str,
        input_chars: int,
        latency_ms: float,
        pred_label: str,
        probs: List[float],
        mask_names: bool = False,
        mask_count: int = 0,
        chapter: int | None = None,
        sample_id: str | None = None,
        runtime_mode: str = "auto",
    ) -> Dict[str, Any]:
        entry = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
            "request_type": request_type,
            "model_version": model_version,
            "input_chars": int(input_chars),
            "mask_names": bool(mask_names),
            "mask_count": int(mask_count),
            "latency_ms": round(float(latency_ms), 2),
            "pred_label": pred_label,
            "probs": [round(float(x), 4) for x in probs],
            "chapter": chapter,
            "sample_id": sample_id,
            "runtime_mode": runtime_mode,
        }
        with self._lock:
            self._buffer.append(entry)
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry

    def get_recent(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            items = list(self._buffer)
        return list(reversed(items[-limit:]))

    def clear_memory(self) -> None:
        with self._lock:
            self._buffer.clear()
