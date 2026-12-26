"""批量章节盲测扫描队列状态机（支持多用户按 session_id 隔离、开始 / 暂停 / 继续 / 停止与高并发限流）。"""

from __future__ import annotations

import os
import threading
import time
from collections import defaultdict
from typing import Any, Dict, List

import numpy as np

from backend.engine import MODEL_DISPLAY, MultiModelEngine, ServerBusyError
from backend.logger import InferenceLogger
from src.utils import read_jsonl, resolve_path


def _build_builtin_demo_queue(chapter_start: int, chapter_end: int) -> List[Dict[str, Any]]:
    """当尚未跑完数据构建时，生成第 76–85 回演示用占位队列，保证 UI 控制流随时可验证。"""
    items: List[Dict[str, Any]] = []
    for ch in range(chapter_start, chapter_end + 1):
        is_front = ch <= 80
        sample_text = (
            "这日贾母在园中赏桂花，宝玉与黛玉、宝钗、凤姐等人说笑顽耍，丫头们捧着新茶与果子往来伺候，满院笑语喧哗，好生热闹。"
            if is_front
            else "却说如今府中家业渐衰，银子周转不开，贾政在书房叹息科场功名未定，园中一派凄凉冷落之象，众人各自忧心。"
        ) * 5
        for idx in (1, 2):
            items.append(
                {
                    "id": f"demo_ch{ch:03d}_{idx:02d}",
                    "chapter": ch,
                    "label": 0 if is_front else 1,
                    "text": sample_text[:400],
                }
            )
    return items


class _ScanSession:
    """单个浏览会话独立的扫描状态机，避免多位同学互相覆盖进度或误停他人任务。"""

    def __init__(self, session_id: str, engine: MultiModelEngine, logger: InferenceLogger) -> None:
        self.session_id = session_id
        self.engine = engine
        self.logger = logger
        self._lock = threading.Lock()
        self._pause_event = threading.Event()
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None

        self._state: str = "IDLE"  # IDLE | RUNNING | PAUSED | STOPPED | COMPLETED
        self._chapter_start: int = 76
        self._chapter_end: int = 85
        self._mask_names: bool = False
        self._step_delay_s: float = 0.15
        self._total_items: int = 0
        self._processed_items: int = 0
        self._current_chapter: int | None = None
        self._results: List[Dict[str, Any]] = []
        self._started_at: float | None = None
        self._finished_at: float | None = None
        self.last_active_at: float = time.time()

    def is_running(self) -> bool:
        with self._lock:
            return self._state in ("RUNNING", "PAUSED")

    def start(
        self,
        queue: List[Dict[str, Any]],
        chapter_start: int,
        chapter_end: int,
        mask_names: bool,
        step_delay_s: float,
    ) -> Dict[str, Any]:
        if self._worker and self._worker.is_alive():
            self.stop()
            self._worker.join(timeout=3.0)

        now = time.time()
        with self._lock:
            self._chapter_start = chapter_start
            self._chapter_end = chapter_end
            self._mask_names = mask_names
            self._step_delay_s = max(0.0, float(step_delay_s))
            self._total_items = len(queue)
            self._processed_items = 0
            self._current_chapter = queue[0]["chapter"] if queue else None
            self._results = []
            self._started_at = now
            self._finished_at = None
            self._state = "RUNNING"
            self.last_active_at = now

        self._stop_event.clear()
        self._pause_event.set()
        self._worker = threading.Thread(target=self._run_loop, args=(queue,), daemon=True)
        self._worker.start()
        return self.get_status()

    def pause(self) -> Dict[str, Any]:
        with self._lock:
            self.last_active_at = time.time()
            if self._state == "RUNNING":
                self._pause_event.clear()
                self._state = "PAUSED"
        return self.get_status()

    def resume(self) -> Dict[str, Any]:
        with self._lock:
            self.last_active_at = time.time()
            if self._state == "PAUSED":
                self._state = "RUNNING"
                self._pause_event.set()
        return self.get_status()

    def stop(self) -> Dict[str, Any]:
        with self._lock:
            self.last_active_at = time.time()
            if self._state in ("RUNNING", "PAUSED"):
                self._stop_event.set()
                self._pause_event.set()
                self._state = "STOPPED"
                self._finished_at = time.time()
        return self.get_status()

    def _run_loop(self, queue: List[Dict[str, Any]]) -> None:
        for item in queue:
            while not self._pause_event.is_set():
                if self._stop_event.is_set():
                    break
                time.sleep(0.05)
            if self._stop_event.is_set():
                break

            ch = int(item["chapter"])
            res = None
            for _attempt in range(5):
                try:
                    res = self.engine.predict_all(
                        text=item["text"],
                        mask_names=self._mask_names,
                        sample_id=item["id"],
                    )
                    break
                except ServerBusyError:
                    if self._stop_event.is_set():
                        break
                    time.sleep(0.25)
            if res is None or self._stop_event.is_set():
                break

            # 仅在非缓存命中且至少有一个可用模型时写磁盘日志，避免高并发回放刷爆磁盘
            if res["consensus_probs"] is not None and not res.get("cache_hit", False):
                self.logger.record(
                    request_type="batch_scan",
                    model_version=f"ensemble({res['prediction_mode']})",
                    input_chars=res["cleaned_chars"],
                    latency_ms=res["total_latency_ms"],
                    pred_label=res["consensus_label"],
                    probs=res["consensus_probs"],
                    mask_names=self._mask_names,
                    mask_count=res["mask_count"],
                    chapter=ch,
                    sample_id=item["id"],
                    runtime_mode=f"{res['runtime_mode']}:{res['prediction_mode']}",
                )

            per_model_s: Dict[str, float | None] = {}
            for mkey in MODEL_DISPLAY:
                mres = res["models"][mkey]
                if mres.get("available") and mres.get("probs") is not None:
                    p0, p1 = mres["probs"][0], mres["probs"][1]
                    per_model_s[mkey] = round(p1 / (p0 + p1 + 1e-12), 4)
                else:
                    per_model_s[mkey] = None

            with self._lock:
                self._current_chapter = ch
                self._processed_items += 1
                self.last_active_at = time.time()
                self._results.append(
                    {
                        "id": item["id"],
                        "chapter": ch,
                        "true_label": int(item["label"]),
                        "prediction_mode": res["prediction_mode"],
                        "consensus_pred": res["consensus_pred"],
                        "consensus_label": res["consensus_label"],
                        "scores_s": per_model_s,
                    }
                )

            if self._step_delay_s > 0:
                time.sleep(self._step_delay_s)

        with self._lock:
            if not self._stop_event.is_set():
                self._state = "COMPLETED"
            self._finished_at = time.time()
            self.last_active_at = self._finished_at

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            self.last_active_at = time.time()
            by_ch: Dict[int, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
            ch_counts: Dict[int, int] = defaultdict(int)
            for r in self._results:
                ch = r["chapter"]
                ch_counts[ch] += 1
                for mkey, sval in r["scores_s"].items():
                    if sval is not None:
                        by_ch[ch][mkey].append(sval)

            chapter_curve: List[Dict[str, Any]] = []
            for ch in sorted(ch_counts.keys()):
                row: Dict[str, Any] = {"chapter": ch, "count": ch_counts[ch]}
                for mkey in MODEL_DISPLAY:
                    vals = by_ch[ch].get(mkey, [])
                    row[mkey] = round(float(np.mean(vals)), 4) if vals else None
                chapter_curve.append(row)

            elapsed = 0.0
            if self._started_at is not None:
                end_t = self._finished_at or time.time()
                elapsed = round(end_t - self._started_at, 2)

            return {
                "session_id": self.session_id,
                "state": self._state,
                "chapter_start": self._chapter_start,
                "chapter_end": self._chapter_end,
                "mask_names": self._mask_names,
                "total_items": self._total_items,
                "processed_items": self._processed_items,
                "progress": round(self._processed_items / max(self._total_items, 1), 4),
                "current_chapter": self._current_chapter,
                "elapsed_seconds": elapsed,
                "chapter_curve": chapter_curve,
            }


class BatchScanManager:
    """多会话隔离的后台异步章节盲测扫描管理器（预缓存语料 + 会话自动回收 + 高并发限流）。"""

    def __init__(self, engine: MultiModelEngine, logger: InferenceLogger) -> None:
        self.engine = engine
        self.logger = logger
        self._mgr_lock = threading.Lock()
        self._sessions: Dict[str, _ScanSession] = {}
        self._max_sessions = max(8, int(os.environ.get("MAX_SCAN_SESSIONS", "64")))
        self._max_running_scans = max(2, int(os.environ.get("MAX_RUNNING_SCANS", "12")))
        self._session_ttl_s = 900.0  # 15 分钟自动清理已完成旧会话

        # 启动时预加载原著章节语料到内存，避免高并发扫描反复读盘
        self._test_by_ch: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        self._novel_by_ch: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        self._preload_corpus()

    def _preload_corpus(self) -> None:
        proc_dir = resolve_path(self.engine.cfg["paths"]["processed_dir"])
        test_file = proc_dir / "test.jsonl"
        novel_file = resolve_path(self.engine.cfg["paths"]["novel_chunks"])

        if test_file.exists():
            for r in read_jsonl(test_file):
                if int(r["label"]) in (0, 1):
                    self._test_by_ch[int(r["chapter"])].append(r)
        if novel_file.exists():
            for r in read_jsonl(novel_file):
                ch = int(r["chapter"])
                rec = dict(r)
                rec.setdefault("label", 0 if ch <= 80 else 1)
                self._novel_by_ch[ch].append(rec)

    def _load_queue_items(self, chapter_start: int, chapter_end: int) -> List[Dict[str, Any]]:
        """按请求章回区间完整构建扫描队列：盲测回优先取 test.jsonl（保留真实盲测 sample_id），其余章回自动由 novel_chunks.jsonl 补齐。"""
        candidates: List[Dict[str, Any]] = []
        for ch in range(chapter_start, chapter_end + 1):
            items = self._test_by_ch.get(ch) or self._novel_by_ch.get(ch) or []
            if items:
                candidates.extend(sorted(items, key=lambda item: item["id"]))

        if not candidates:
            candidates = _build_builtin_demo_queue(chapter_start, chapter_end)

        candidates.sort(key=lambda r: (int(r["chapter"]), r["id"]))
        return candidates

    def _cleanup_stale_locked(self) -> None:
        now = time.time()
        stale = [
            sid
            for sid, sess in self._sessions.items()
            if not sess.is_running() and (now - sess.last_active_at) > self._session_ttl_s
        ]
        for sid in stale:
            self._sessions.pop(sid, None)

        while len(self._sessions) >= self._max_sessions:
            idle_candidates = [
                (sess.last_active_at, sid)
                for sid, sess in self._sessions.items()
                if not sess.is_running()
            ]
            if not idle_candidates:
                break
            _, oldest_sid = min(idle_candidates)
            self._sessions.pop(oldest_sid, None)

    def _get_or_create_session(self, session_id: str) -> _ScanSession:
        sid = (session_id or "default").strip()[:64] or "default"
        with self._mgr_lock:
            self._cleanup_stale_locked()
            if sid not in self._sessions:
                self._sessions[sid] = _ScanSession(sid, self.engine, self.logger)
            return self._sessions[sid]

    def start(
        self,
        chapter_start: int = 76,
        chapter_end: int = 85,
        mask_names: bool = False,
        step_delay_s: float = 0.12,
        session_id: str = "default",
    ) -> Dict[str, Any]:
        sid = (session_id or "default").strip()[:64] or "default"
        with self._mgr_lock:
            self._cleanup_stale_locked()
            running_others = sum(
                1 for k, s in self._sessions.items() if k != sid and s.is_running()
            )
            if running_others >= self._max_running_scans:
                raise ServerBusyError(
                    f"当前同时进行批量扫描的同学较多（{running_others} 个活跃任务），请稍候 3 秒再点开始。"
                )
            if sid not in self._sessions:
                self._sessions[sid] = _ScanSession(sid, self.engine, self.logger)
            sess = self._sessions[sid]

        queue = self._load_queue_items(chapter_start, chapter_end)
        return sess.start(
            queue=queue,
            chapter_start=chapter_start,
            chapter_end=chapter_end,
            mask_names=mask_names,
            step_delay_s=step_delay_s,
        )

    def pause(self, session_id: str = "default") -> Dict[str, Any]:
        return self._get_or_create_session(session_id).pause()

    def resume(self, session_id: str = "default") -> Dict[str, Any]:
        return self._get_or_create_session(session_id).resume()

    def stop(self, session_id: str = "default") -> Dict[str, Any]:
        return self._get_or_create_session(session_id).stop()

    def get_status(self, session_id: str = "default") -> Dict[str, Any]:
        return self._get_or_create_session(session_id).get_status()

    def stats(self) -> Dict[str, int]:
        with self._mgr_lock:
            running = sum(1 for s in self._sessions.values() if s.is_running())
            return {
                "total_sessions": len(self._sessions),
                "running_scans": running,
                "max_running_scans": self._max_running_scans,
            }
