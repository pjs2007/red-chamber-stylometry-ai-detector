"""FastAPI 统一推理、异步扫描队列与日志微服务主入口。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from backend.engine import MultiModelEngine, ServerBusyError
from backend.logger import InferenceLogger
from src.utils import load_config, read_jsonl, resolve_path
from backend.scan_manager import BatchScanManager


cfg = load_config()
engine = MultiModelEngine()
logger = InferenceLogger(resolve_path(cfg["paths"]["logs_dir"]) / "inference_logs.jsonl")
scan_manager = BatchScanManager(engine=engine, logger=logger)
_METRICS_CACHE: Dict[str, Any] | None = None
_SAMPLES_CACHE: Dict[str, Any] | None = None

app = FastAPI(
    title="红楼梦多尺度文风断层盲测与 AI 仿写检测 API",
    version="1.0.0",
    description="基于 TextCNN (~3M) / MacBERT-Large (325M) / Qwen2.5-7B-LoRA (7.6B) 的统一推理与扫描微服务。",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=15, max_length=5000, description="待鉴伪的中文文本段落（15–5000 字）")
    mask_names: bool = Field(default=False, description="是否开启去人名消融（统一替换为“某人”）")
    sample_id: str | None = Field(default=None, max_length=80, description="可选：盲测样例 ID（用于未加载大模型时精确匹配历史实验回放）")


class ScanStartRequest(BaseModel):
    chapter_start: int = Field(default=76, ge=1, le=120)
    chapter_end: int = Field(default=85, ge=1, le=120)
    mask_names: bool = Field(default=False)
    step_delay_s: float = Field(default=0.12, ge=0.0, le=2.0)
    session_id: str = Field(default="default", max_length=64, description="独立浏览会话 ID，支持多用户隔离扫描")


@app.get("/health")
def health() -> Dict[str, Any]:
    info = engine.health_info()
    info["scan_sessions"] = scan_manager.stats()
    return info


@app.post("/api/v1/predict")
def predict_single(req: PredictRequest) -> Dict[str, Any]:
    try:
        res = engine.predict_all(text=req.text, mask_names=req.mask_names, sample_id=req.sample_id)
    except ServerBusyError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc

    # LRU 缓存命中的高并发重复请求不再重复写磁盘，减轻高并发 I/O 压力
    if not res.get("cache_hit", False):
        for mkey, mres in res["models"].items():
            if not mres.get("available") or mres.get("probs") is None:
                continue
            logger.record(
                request_type="single_replay" if mres["source"] == "cached_blind_test" else "single",
                model_version=mres["display_name"],
                input_chars=res["cleaned_chars"],
                latency_ms=mres["latency_ms"],
                pred_label=mres["pred_label"],
                probs=mres["probs"],
                mask_names=req.mask_names,
                mask_count=res["mask_count"],
                sample_id=mres.get("matched_sample_id") or req.sample_id,
                runtime_mode=f"{res['runtime_mode']}:{mres['source']}",
            )
    return res


@app.post("/api/v1/scan/start")
def scan_start(req: ScanStartRequest) -> Dict[str, Any]:
    if req.chapter_start > req.chapter_end:
        raise HTTPException(status_code=400, detail="起始回号不能大于结束回号")
    try:
        return scan_manager.start(
            chapter_start=req.chapter_start,
            chapter_end=req.chapter_end,
            mask_names=req.mask_names,
            step_delay_s=req.step_delay_s,
            session_id=req.session_id,
        )
    except ServerBusyError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc


@app.post("/api/v1/scan/pause")
def scan_pause(session_id: str = Query(default="default", max_length=64)) -> Dict[str, Any]:
    return scan_manager.pause(session_id=session_id)


@app.post("/api/v1/scan/resume")
def scan_resume(session_id: str = Query(default="default", max_length=64)) -> Dict[str, Any]:
    return scan_manager.resume(session_id=session_id)


@app.post("/api/v1/scan/stop")
def scan_stop(session_id: str = Query(default="default", max_length=64)) -> Dict[str, Any]:
    return scan_manager.stop(session_id=session_id)


@app.get("/api/v1/scan/status")
def scan_status(session_id: str = Query(default="default", max_length=64)) -> Dict[str, Any]:
    return scan_manager.get_status(session_id=session_id)


@app.get("/api/v1/logs")
def get_logs(limit: int = Query(default=40, ge=1, le=200)) -> Dict[str, Any]:
    return {"logs": logger.get_recent(limit=limit)}


@app.get("/api/v1/metrics")
def get_metrics() -> Dict[str, Any]:
    global _METRICS_CACHE
    if _METRICS_CACHE is not None:
        return _METRICS_CACHE
    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
    fig_dir = resolve_path(cfg["paths"]["figures_dir"])
    summary_path = metrics_dir / "evaluation_summary.json"
    dataset_stats_path = resolve_path(cfg["paths"]["processed_dir"]) / "dataset_stats.json"

    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    dataset_stats = json.loads(dataset_stats_path.read_text(encoding="utf-8")) if dataset_stats_path.exists() else {}
    figures = sorted(p.name for p in fig_dir.glob("*.png")) if fig_dir.exists() else []
    payload = {
        "has_evaluation": bool(summary),
        "summary": summary,
        "dataset_stats": dataset_stats,
        "figures": figures,
    }
    if summary:
        _METRICS_CACHE = payload
    return payload


@app.get("/api/v1/figures/{filename}")
def get_figure(filename: str) -> FileResponse:
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="非法文件名")
    fig_path = resolve_path(cfg["paths"]["figures_dir"]) / filename
    if not fig_path.exists():
        raise HTTPException(status_code=404, detail="图表文件不存在")
    return FileResponse(fig_path, media_type="image/png")


@app.get("/api/v1/samples")
def get_preset_samples() -> Dict[str, Any]:
    """返回三类演示样例文本（优先读取真实盲测集，结果常驻内存支撑高并发访问）。"""
    global _SAMPLES_CACHE
    if _SAMPLES_CACHE is not None:
        return _SAMPLES_CACHE
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    test_file = proc_dir / "test.jsonl"
    ood_file = resolve_path(cfg["paths"]["ood_dir"]) / "gemini_ood_imitations.jsonl"

    samples: Dict[str, Dict[str, Any]] = {}
    if test_file.exists():
        recs = read_jsonl(test_file)
        for lbl, key in ((0, "front80"), (1, "back40"), (2, "ai_imitation")):
            matched = [r for r in recs if int(r["label"]) == lbl]
            if matched:
                pick = matched[0]
                samples[key] = {
                    "id": pick["id"],
                    "chapter": pick["chapter"],
                    "source": pick.get("source_model", ""),
                    "text": pick["text"],
                }

    if "ai_imitation" not in samples and ood_file.exists():
        ood_recs = read_jsonl(ood_file)
        if ood_recs:
            samples["ai_imitation"] = {
                "id": ood_recs[0]["id"],
                "chapter": ood_recs[0]["chapter"],
                "source": "Gemini-OOD",
                "text": ood_recs[0]["text"],
            }

    # 离线兜底样例
    samples.setdefault(
        "front80",
        {
            "chapter": 78,
            "source": "内置演示样例",
            "text": "这日午后晴朗，怡红院中海棠花开得正好，几个丫鬟在廊下说笑做针线。宝玉睡醒出来，见窗外日影斜斜照在竹帘上，便叫袭人斟一碗清茶，又问今日老太太上房可曾打发人来传话。袭人笑道：“方才鸳鸯姐姐还过来瞧了一眼，说老太太午间精神极好，晚饭后要叫众姊妹一处说笑行令呢。”宝玉听罢喜笑颜开，忙换了新衣往潇湘馆邀黛玉同行。",
        },
    )
    samples.setdefault(
        "back40",
        {
            "chapter": 82,
            "source": "内置演示样例",
            "text": "且说贾政自那日从外头衙门回来，见府中用度日渐支绌，田庄租息又比往年短少许多，心中甚是焦灼。次日早起便叫来林之孝与赖大细细核对账目，吩咐往后一切无益排场俱行省俭，又命传话给宝玉，务须收心攻读四书举业，切不可再终日流连内帏荒废光阴。众人听命而去，府中上下一时渐显肃静萧索。",
        },
    )
    _SAMPLES_CACHE = {"samples": samples}
    return _SAMPLES_CACHE
