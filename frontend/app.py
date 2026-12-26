"""Streamlit 可视化交互界面：
1) 单段未知文本实时鉴伪（并排展示三模型置信度 + 去人名消融切换）
2) 批量章节盲测扫描队列（开始/暂停/继续/停止控制 + 动态刷新偏移曲线 + 实时日志）
3) 离线多尺度实验评估看板（汇总表 + 7 张高清论文级图表）
"""

from __future__ import annotations

import os
import time
import uuid
from typing import Any, Dict, List

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st


DEFAULT_API_URL = os.environ.get("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
LABEL_COLORS = {
    "前80回原著": "#2E6F9E",
    "后40回续书": "#D96B43",
    "当代AI仿写": "#3B9A6E",
}
MODEL_COLORS = {
    "textcnn": "#4C78A8",
    "macbert_large": "#F58518",
    "qwen25_7b_lora": "#54A24B",
}
MODEL_TITLES = {
    "textcnn": "TextCNN (~3M)",
    "macbert_large": "MacBERT-Large (325M)",
    "qwen25_7b_lora": "Qwen2.5-7B-LoRA (7.6B)",
}

st.set_page_config(
    page_title="红楼梦文风断层盲测与 AI 仿写检测系统",
    page_icon="📜",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .hero-card {
        background: linear-gradient(120deg, #1E3A5F 0%, #3A506B 60%, #5C3D2E 100%);
        color: #FFFFFF;
        padding: 1.25rem 1.6rem;
        border-radius: 12px;
        margin-bottom: 1.1rem;
    }
    .hero-card h2 { margin: 0 0 0.35rem 0; font-size: 1.55rem; color: #FFFFFF; }
    .hero-card p { margin: 0; opacity: 0.92; font-size: 0.95rem; }
    .status-pill {
        display: inline-block;
        padding: 0.22rem 0.72rem;
        border-radius: 999px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def api_get(base_url: str, path: str, params: Dict[str, Any] | None = None, timeout: float = 15.0) -> Dict[str, Any] | None:
    try:
        r = requests.get(f"{base_url}{path}", params=params, timeout=timeout)
        r.raise_for_status()
        return r.json()
    except Exception:
        return None


def api_post(
    base_url: str,
    path: str,
    payload: Dict[str, Any] | None = None,
    params: Dict[str, Any] | None = None,
    timeout: float = 60.0,
) -> Dict[str, Any] | None:
    try:
        r = requests.post(f"{base_url}{path}", json=payload or {}, params=params, timeout=timeout)
        if r.status_code == 429:
            detail = r.json().get("detail", "当前访问人数较多，请稍候 2 秒再试。")
            st.warning(f"⏳ {detail}")
            return None
        r.raise_for_status()
        return r.json()
    except Exception as exc:
        st.error(f"后端接口调用失败 ({path})：{exc}")
        return None


@st.cache_data(ttl=300, show_spinner=False)
def cached_api_get(base_url: str, path: str) -> Dict[str, Any] | None:
    """对静态样例与离线评估 JSON 启用内存缓存，防止全班高并发打开页面时反复冲击后端。"""
    return api_get(base_url, path, timeout=10.0)


@st.cache_data(ttl=600, show_spinner=False)
def cached_figure_bytes(base_url: str, fname: str) -> bytes | None:
    try:
        r = requests.get(f"{base_url}/api/v1/figures/{fname}", timeout=10.0)
        r.raise_for_status()
        return r.content
    except Exception:
        return None


def render_model_bar(
    display_name: str,
    probs: List[float] | None,
    pred_label: str,
    latency_ms: float,
    source: str,
    available: bool = True,
    reason: str | None = None,
    weight: float | None = None,
) -> None:
    if not available or probs is None:
        st.markdown(f"#### {display_name}")
        st.warning(f"⚪ **不可用（未加载）**\n\n{reason or '当前运行环境未加载该模型权重，已自动排除出综合融合，不产生模拟概率。'}")
        return

    labels = ["前80回原著", "后40回续书", "当代AI仿写"]
    colors = [LABEL_COLORS[l] for l in labels]
    fig = go.Figure(
        go.Bar(
            x=[p * 100 for p in probs],
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{p*100:.1f}%" for p in probs],
            textposition="outside",
        )
    )
    fig.update_layout(
        title=dict(text=f"<b>{display_name}</b>", font=dict(size=14)),
        xaxis=dict(range=[0, 118], title="置信度 (%)", showgrid=True, gridcolor="#ECEFF1"),
        yaxis=dict(autorange="reversed"),
        height=230,
        margin=dict(l=10, r=20, t=42, b=32),
        plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig, use_container_width=True)
    badge = "🟢 实时模型推理" if source == "live_model" else "🔵 历史实验回放（A100盲测缓存）"
    w_txt = f" ｜ 有效融合权重：`{weight*100:.1f}%`" if weight is not None else ""
    st.caption(f"判定：**{pred_label}** ｜ 耗时：`{latency_ms:.2f} ms`{w_txt} ｜ 来源：{badge}")


def render_drift_chart(curve: List[Dict[str, Any]], ch_start: int, ch_end: int) -> None:
    fig = go.Figure()
    if ch_start <= 80 <= ch_end:
        fig.add_vrect(x0=ch_start - 0.5, x1=80.5, fillcolor="#EAF2F8", opacity=0.45, line_width=0)
        fig.add_vrect(x0=80.5, x1=ch_end + 0.5, fillcolor="#FDEDEC", opacity=0.45, line_width=0)
        fig.add_vline(
            x=80.5,
            line_dash="dash",
            line_color="#C0392B",
            line_width=2.2,
            annotation_text="第 80 / 81 回理论断层线",
            annotation_position="top right",
        )
    fig.add_hline(y=0.5, line_dash="dot", line_color="#7F8C8D")

    if curve:
        chs = [row["chapter"] for row in curve]
        for mkey, title in MODEL_TITLES.items():
            ys = [row.get(mkey) for row in curve]
            if all(v is None for v in ys):
                continue
            fig.add_trace(
                go.Scatter(
                    x=chs,
                    y=ys,
                    mode="lines+markers",
                    name=title,
                    line=dict(color=MODEL_COLORS[mkey], width=2.8),
                    marker=dict(size=8),
                )
            )

    fig.update_layout(
        title="实时批量盲测：逐回后 40 回风格倾向偏移曲线  S = P1 / (P0 + P1)",
        xaxis=dict(title="章回序号", dtick=1, range=[ch_start - 0.5, ch_end + 0.5]),
        yaxis=dict(title="续书文风倾向得分 S", range=[-0.05, 1.1]),
        height=400,
        margin=dict(l=20, r=20, t=55, b=35),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
    )
    st.plotly_chart(fig, use_container_width=True)


# -------------------- 侧边栏：后端连接与模式监测 --------------------
with st.sidebar:
    st.header("⚙️ 服务连接与状态")
    api_url = st.text_input(
        "FastAPI 后端地址",
        value=st.session_state.get("api_url", DEFAULT_API_URL),
        help="本地默认 http://127.0.0.1:8000；若连接 Colab A100，可粘贴 cloudflared 公网链接。",
    ).rstrip("/")
    st.session_state["api_url"] = api_url

    if "session_id" not in st.session_state:
        st.session_state["session_id"] = uuid.uuid4().hex[:10]
    session_id = st.session_state["session_id"]

    health = api_get(api_url, "/health", timeout=4.0)
    if health:
        st.success(f"后端在线 ｜ 模式：`{health['runtime_mode']}`")
        st.caption(f"独立会话 ID：`{session_id}`（多人同时体验互不干扰）")
        st.markdown("**已挂载模型状态：**")
        status_label = {
            "live": "实时推理可用",
            "replay_only": "未加载（仅盲测样例历史回放）",
            "unavailable": "不可用（未加载）",
        }
        for mkey, st_txt in health["models"].items():
            icon = "🟢" if st_txt == "live" else ("🔵" if st_txt == "replay_only" else "⚪")
            st.markdown(f"- {icon} `{MODEL_TITLES.get(mkey, mkey)}`：{status_label.get(st_txt, st_txt)}")
    else:
        st.error("无法连接 FastAPI 后端，请先启动 `uvicorn backend.main:app` 或检查云端隧道链接。")

    st.divider()
    st.markdown(
        "**项目特性**\n"
        "- 三组跨量级模型（3M → 325M → 7.6B）\n"
        "- 临界区（76–85回）+ 全域随机防泄漏划分\n"
        "- 去人名（`某人`）风格消融验证\n"
        "- 全流程结构化日志与状态机队列"
    )

# -------------------- 顶部横幅 --------------------
st.markdown(
    """
    <div class="hero-card">
      <h2>📜 基于多尺度深度学习的《红楼梦》文风断层盲测与 AI 仿写检测系统</h2>
      <p>Multi-Scale Stylometric Breakpoint Blind Testing & LLM Imitation Detection (TextCNN · MacBERT-Large · Qwen2.5-7B-LoRA)</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3 = st.tabs(
    ["🔍 单段未知文本实时鉴伪", "📡 批量章节盲测扫描队列", "📊 多尺度实验评估看板"]
)

# ==================== Tab 1: 单段文本实时鉴伪 ====================
with tab1:
    st.subheader("输入任意未知段落，并排对比三组跨量级模型的风格置信度")

    if "input_text" not in st.session_state:
        st.session_state["input_text"] = ""
    if "preset_sample_id" not in st.session_state:
        st.session_state["preset_sample_id"] = None
    if "preset_sample_text" not in st.session_state:
        st.session_state["preset_sample_text"] = ""

    preset_data = cached_api_get(api_url, "/api/v1/samples") or {}
    presets = preset_data.get("samples", {})

    bcol1, bcol2, bcol3, bcol4 = st.columns([1.2, 1.2, 1.2, 1.8])
    with bcol1:
        if st.button("📖 填入前80回样例", use_container_width=True) and "front80" in presets:
            st.session_state["input_text"] = presets["front80"]["text"]
            st.session_state["preset_sample_id"] = presets["front80"].get("id")
            st.session_state["preset_sample_text"] = presets["front80"]["text"]
    with bcol2:
        if st.button("📕 填入后40回样例", use_container_width=True) and "back40" in presets:
            st.session_state["input_text"] = presets["back40"]["text"]
            st.session_state["preset_sample_id"] = presets["back40"].get("id")
            st.session_state["preset_sample_text"] = presets["back40"]["text"]
    with bcol3:
        if st.button("🤖 填入 AI 仿写样例", use_container_width=True) and "ai_imitation" in presets:
            st.session_state["input_text"] = presets["ai_imitation"]["text"]
            st.session_state["preset_sample_id"] = presets["ai_imitation"].get("id")
            st.session_state["preset_sample_text"] = presets["ai_imitation"]["text"]
    with bcol4:
        mask_toggle = st.toggle("🛡️ 开启去人名消融（专有姓名及别称替换为“某人”）", value=False)

    user_text = st.text_area(
        "待检测古典/仿写文本（建议 100–600 字，系统将自动执行统一去伪特征清洗）",
        key="input_text",
        height=170,
        placeholder="在此粘贴任意《红楼梦》段落或大模型生成的“伪红楼梦”仿写文本……",
    )

    # 若用户手动修改了预设样例文本，自动清除 sample_id，避免误用历史回放缓存
    matched_sample_id = (
        st.session_state.get("preset_sample_id")
        if user_text.strip() and user_text.strip() == st.session_state.get("preset_sample_text", "").strip()
        else None
    )

    if st.button("🚀 立即执行多模型联合鉴伪", type="primary"):
        if len(user_text.strip()) < 15:
            st.warning("请至少输入 15 个字以上的文本再进行鉴伪。")
        else:
            with st.spinner("正在执行真实模型推理 / 历史盲测核验……"):
                resp = api_post(
                    api_url,
                    "/api/v1/predict",
                    {
                        "text": user_text,
                        "mask_names": mask_toggle,
                        "sample_id": matched_sample_id,
                    },
                )
            if resp:
                st.session_state["last_single_resp"] = resp

    if "last_single_resp" in st.session_state:
        res = st.session_state["last_single_resp"]
        pmode = res.get("prediction_mode", "unavailable")
        eff_w = res.get("effective_weights", {})
        weight_desc = " + ".join(
            f"{MODEL_TITLES.get(k, k)} ({w*100:.0f}%)" for k, w in eff_w.items()
        )

        cache_tag = " ｜ ⚡ 并发缓存命中" if res.get("cache_hit") else ""
        if pmode == "live_inference":
            st.success(f"🟢 **实时模型推理模式** ｜ 当前参与融合的模型及归一化权重：{weight_desc}{cache_tag}")
        elif pmode == "historical_replay":
            st.info(f"🔵 **历史实验回放模式**（本结果来自 A100 独立盲测真实预测记录，非本机实时推理）｜ 融合权重：{weight_desc}{cache_tag}")
        elif pmode == "hybrid_live_and_replay":
            live_names = "、".join(MODEL_TITLES.get(k, k) for k in res.get("live_models", []))
            replay_names = "、".join(MODEL_TITLES.get(k, k) for k in res.get("replay_models", []))
            st.info(
                f"🟡 **实时推理 + 历史实验回放混合展示** ｜ 实时推理：`{live_names}`；历史盲测回放：`{replay_names}` ｜ 融合权重：{weight_desc}{cache_tag}"
            )
        else:
            st.error("⚪ **当前无可用模型**：自由文本需要至少加载一个本地权重（如 TextCNN / MacBERT）；或点击上方预设盲测样例查看真实历史实验回放。")

        c_probs = res.get("consensus_probs")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("综合判定类别", res["consensus_label"])
        m2.metric("AI 仿写风险概率", f"{c_probs[2]*100:.1f}%" if c_probs else "不可用")
        m3.metric("清洗后字数 / 去人名次", f"{res['cleaned_chars']} 字 / {res['mask_count']} 次")
        m4.metric("总耗时", f"{res['total_latency_ms']:.1f} ms")

        if res["mask_names"]:
            st.info(f"**去人名消融预处理预览**（共替换 {res['mask_count']} 处专名）：{res['processed_preview']}")

        c1, c2, c3 = st.columns(3)
        for col, mkey in zip((c1, c2, c3), ("textcnn", "macbert_large", "qwen25_7b_lora")):
            with col:
                mr = res["models"][mkey]
                render_model_bar(
                    mr["display_name"],
                    mr.get("probs"),
                    mr["pred_label"],
                    mr["latency_ms"],
                    mr["source"],
                    available=mr.get("available", True),
                    reason=mr.get("reason"),
                    weight=eff_w.get(mkey),
                )

# ==================== Tab 2: 批量章节盲测扫描队列 ====================
with tab2:
    st.subheader("批量章节盲测扫描队列（支持开始、暂停、继续、停止与动态曲线刷新）")

    cfg_c1, cfg_c2, cfg_c3 = st.columns([2.2, 1.2, 1.3])
    with cfg_c1:
        ch_range = st.slider("扫描章回区间（默认第 76–85 回隐藏临界区）", 1, 120, (76, 85))
    with cfg_c2:
        step_delay = st.slider("演示步进间隔 (秒)", 0.0, 0.8, 0.12, 0.04)
    with cfg_c3:
        scan_mask = st.toggle("扫描时开启去人名消融", value=False)

    ctrl1, ctrl2, ctrl3, ctrl4 = st.columns(4)
    with ctrl1:
        if st.button("▶️ 开始扫描", type="primary", use_container_width=True):
            api_post(
                api_url,
                "/api/v1/scan/start",
                {
                    "chapter_start": ch_range[0],
                    "chapter_end": ch_range[1],
                    "mask_names": scan_mask,
                    "step_delay_s": step_delay,
                    "session_id": session_id,
                },
            )
    with ctrl2:
        if st.button("⏸️ 暂停", use_container_width=True):
            api_post(api_url, "/api/v1/scan/pause", params={"session_id": session_id})
    with ctrl3:
        if st.button("⏯️ 继续", use_container_width=True):
            api_post(api_url, "/api/v1/scan/resume", params={"session_id": session_id})
    with ctrl4:
        if st.button("⏹️ 停止", use_container_width=True):
            api_post(api_url, "/api/v1/scan/stop", params={"session_id": session_id})

    def _render_live_scan_panel() -> None:
        status = api_get(api_url, "/api/v1/scan/status", params={"session_id": session_id}, timeout=4.0)
        logs_resp = api_get(api_url, "/api/v1/logs", params={"limit": 25}, timeout=4.0)

        if not status:
            st.warning("等待连接后端扫描服务……")
            return

        state_map = {
            "IDLE": "⚪ 空闲待命",
            "RUNNING": "🟢 正在扫描",
            "PAUSED": "🟡 已暂停（可点击继续）",
            "STOPPED": "🔴 已手动停止",
            "COMPLETED": "✅ 扫描已完成",
        }
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("队列状态", state_map.get(status["state"], status["state"]))
        s2.metric("扫描进度", f"{status['processed_items']} / {status['total_items']} 段")
        s3.metric("当前章回", f"第 {status['current_chapter']} 回" if status["current_chapter"] else "-")
        s4.metric("已用时间", f"{status['elapsed_seconds']:.1f} s")

        st.progress(min(1.0, max(0.0, float(status["progress"]))))
        render_drift_chart(status.get("chapter_curve", []), status["chapter_start"], status["chapter_end"])

        st.markdown("#### 🧾 实时推理与扫描日志（JSONL 持久化同步）")
        logs = (logs_resp or {}).get("logs", [])
        if logs:
            df_logs = pd.DataFrame(logs)[
                ["timestamp", "request_type", "model_version", "chapter", "input_chars", "latency_ms", "pred_label", "probs"]
            ]
            df_logs.columns = ["时间", "类型", "模型版本", "章回", "字数", "耗时(ms)", "预测类别", "三类概率"]
            st.dataframe(df_logs, use_container_width=True, height=260, hide_index=True)
        else:
            st.caption("暂无推理日志。执行一次单段鉴伪或点击上方“开始扫描”后将实时记录。")

    # 使用 st.fragment 实现平滑增量刷新（1.5s 间隔兼顾全班高并发稳定性）
    if hasattr(st, "fragment"):
        @st.fragment(run_every=1.5)
        def _live_scan_fragment() -> None:
            _render_live_scan_panel()

        _live_scan_fragment()
    else:
        _render_live_scan_panel()
        if st.button("🔄 手动刷新进度与日志"):
            st.rerun()

# ==================== Tab 3: 多尺度实验评估看板 ====================
with tab3:
    st.subheader("独立盲测集评估指标、统计显著性检验与科研图表总览")
    metrics_payload = cached_api_get(api_url, "/api/v1/metrics")

    if not metrics_payload or not metrics_payload.get("has_evaluation"):
        st.info("尚未检测到完整的离线评估结果。请先在 Colab A100 运行 `02_train_eval_a100.ipynb`，图表与指标表将自动展示于此。")
    else:
        summary = metrics_payload["summary"]
        rows = []
        for mkey, title in MODEL_TITLES.items():
            if mkey not in summary.get("models", {}):
                continue
            m = summary["models"][mkey]
            t = m["test_all"]
            tm = m["test_masked"]
            ht = m["critical_zone"].get("hypothesis_test", {})
            ood = m.get("ood_detection", {})
            rows.append(
                {
                    "模型": title,
                    "Accuracy": f"{t['accuracy']*100:.2f}%",
                    "Macro-P": f"{t['macro_precision']*100:.2f}%",
                    "Macro-R": f"{t['macro_recall']*100:.2f}%",
                    "Macro-F1": f"{t['macro_f1']*100:.2f}%",
                    "Macro-AUC": f"{t['macro_auc']:.4f}",
                    "去人名 F1": f"{tm['macro_f1']*100:.2f}%",
                    "80→81跃迁 ΔS": f"+{ht['delta_jump']:.3f}" if ht else "-",
                    "OOD 检出率": f"{ood['ai_detection_rate']*100:.1f}%" if ood else "-",
                    "推理耗时(ms)": f"{m['avg_infer_ms']:.2f}",
                }
            )
        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        figs = metrics_payload.get("figures", [])
        if figs:
            st.markdown("### 📈 自动生成的高清论文级实验图表")
            for idx in range(0, len(figs), 2):
                cols = st.columns(2)
                for col, fname in zip(cols, figs[idx : idx + 2]):
                    with col:
                        img_bytes = cached_figure_bytes(api_url, fname)
                        if img_bytes:
                            st.image(img_bytes, caption=fname, use_container_width=True)
                        else:
                            st.warning(f"无法加载图表：{fname}")
