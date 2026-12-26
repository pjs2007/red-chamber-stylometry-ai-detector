<div align="center">

# 基于多尺度深度学习的《红楼梦》文风断层盲测与 AI 仿写检测系统

**Multi-Scale Deep Learning for Classical Chinese Stylometry Breakpoint Verification & LLM Imitation Detection**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/Transformers-4.46%2B-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/docs/transformers)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111%2B-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.36%2B-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Release](https://img.shields.io/badge/Weights-v1.0--weights-1B365D?style=flat-square&logo=github)](https://github.com/pjs2007/red-chamber-stylometry-ai-detector/releases/tag/v1.0-weights)
[![License: MIT](https://img.shields.io/badge/License-MIT-2A7B5F?style=flat-square)](LICENSE)

</div>

---

## 项目简介

本项目面向**古典文学作者文风辨析**与**大模型生成文本鉴伪**两大挑战，以《红楼梦》为实证对象，在严格按章回防泄漏隔离的条件下，同步验证两个核心问题：（1）第 80 回与第 81 回之间是否存在统计意义上的写作风格断层；（2）如何精准区分清代原著文本与当代大语言模型生成的“伪红楼梦”仿写段落（含训练未见的闭源模型 OOD 样本）。项目构建了跨越 3,000 倍参数量级的三模型基准（`TextCNN ~3M` / `MacBERT-Large 325M` / `Qwen2.5-7B-LoRA 7.15B`）与软融合集成框架，并落地为前后端解耦的 **FastAPI + Streamlit** 实时鉴伪与批量扫描系统。

---

## 系统演示

系统采用前后端分离设计，提供 **单段实时鉴伪**、**可暂停/恢复的批量章节盲测扫描队列** 以及 **多尺度评估看板** 三个交互模块。下方为基于 V3 实测数据生成的第 76–85 回隐藏临界区逐回动态扫描演示：

<div align="center">
  <img src="docs/assets/critical_zone_scan_demo.gif" alt="第76-85回隐藏临界区动态扫描演示" width="90%" />
</div>

<!-- 录屏或截取本地 Streamlit 网页后，将图片保存至 docs/assets/ui_screenshot.png 并取消下行注释即可直接展示实机界面：
<div align="center">
  <img src="docs/assets/ui_screenshot.png" alt="Streamlit 实时交互界面实机截图" width="90%" />
</div>
-->

| 交互模块 | 核心能力与技术特性 |
| :--- | :--- |
| **🔍 单段未知文本实时鉴伪** | 输入任意中文段落，并排输出已加载模型的真实置信度柱状图，并**严格区分「实时推理」与「历史实验回放」**；未加载模型明确显示不可用且自动按有效模型重新归一化融合权重（零启发式模拟）。支持一键切换 **387 专名去人名消融对照**。 |
| **📡 批量章节盲测扫描队列** | 后端基于 `threading.Event` 实现五态状态机（`IDLE / RUNNING / PAUSED / STOPPED / COMPLETED`），前端支持 **开始 / 暂停 / 继续 / 停止** 实时控制与每秒增量刷新偏移曲线。 |
| **📊 评估看板与实时日志** | 内置结构化 JSONL 推理日志（Colab A100 已实测落盘 165 条，三模型联合在线推理均值约 **110 ms/段**），并直接集成全套 9 张 300-DPI 实验图表。 |

<details>
<summary>查看真实 A100 线上推理日志样例（节选自 <code>outputs/logs/inference_logs.jsonl</code>）</summary>

```json
{"timestamp": "2026-12-21 13:00:40.258", "request_type": "single", "model_version": "TextCNN (~3M)", "input_chars": 486, "mask_names": false, "latency_ms": 271.86, "pred_label": "前80回原著", "probs": [0.9972, 0.0028, 0.0], "runtime_mode": "a100_live"}
{"timestamp": "2026-12-21 13:00:40.265", "request_type": "single", "model_version": "MacBERT-Large (325M)", "input_chars": 486, "mask_names": false, "latency_ms": 232.7, "pred_label": "前80回原著", "probs": [0.9963, 0.0033, 0.0005], "runtime_mode": "a100_live"}
{"timestamp": "2026-12-21 13:00:40.267", "request_type": "single", "model_version": "Qwen2.5-7B-LoRA (7.6B)", "input_chars": 486, "mask_names": false, "latency_ms": 290.52, "pred_label": "前80回原著", "probs": [1.0, 0.0, 0.0], "runtime_mode": "a100_live"}
```

</details>

---

## 核心研究发现

### 发现一：第 80 → 81 回存在极端显著的断崖式文风跃迁

在训练阶段完全隐藏第 76–85 回（共 265 条盲测段落）的条件下，定义条件后 40 回文风倾向得分 $S = P_1 / (P_0 + P_1)$。为避免同一章回内多段落相关性引起的伪重复（Pseudoreplication），主假设检验先将每一回聚合成单一独立章回均值，再对前 5 回（第 76–80 回）与后 5 回（第 81–85 回）执行严格章回级精确单侧 Mann-Whitney U 检验与 Welch $t$ 检验：

<div align="center">
  <img src="outputs/figures/05_critical_zone_drift_76_85.png" alt="第76-85回隐藏临界区文风断层跃迁曲线" width="88%" />
</div>

| 模型 | 第 76–80 回章回均值 | 第 81–85 回章回均值 | 净跃迁 $\Delta S$ | 章回级 MW-U (精确 $p$, $n=5$ vs $5$) | 章回级 Welch $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| TextCNN (~3M) | 0.0673 | 0.6290 | +0.5617 | `25.0` (**$p = 0.00397$**) | $3.06 \times 10^{-8}$ |
| MacBERT-Large V3 (325M) | 0.0439 | 0.8660 | **+0.8221** | `25.0` (**$p = 0.00397$**) | **$9.36 \times 10^{-12}$** |
| Qwen2.5-7B-LoRA (7.6B) | 0.1157 | 0.8463 | +0.7307 | `25.0` (**$p = 0.00397$**) | $1.02 \times 10^{-5}$ |
| **三模型软融合集成** | **0.0826** | **0.8214** | **+0.7388** | **`25.0` ($p = 0.00397$)** | **$1.98 \times 10^{-6}$** |

> **统计严谨性说明**：在 $n_1=5, n_2=5$ 的章回级精确检验下，四个模型前后区零重叠，均达到精确单侧 Mann-Whitney U 的理论最小下限 $p = 1/\binom{10}{5} = 0.00397 < 0.01$；在下方全书 120 回（$n_1=80$ 回 vs $n_2=40$ 回）严格章回级独立检验中，Mann-Whitney U 更达到 **$p = 7.64 \times 10^{-19}$**（Welch $p = 3.02 \times 10^{-68}$，Cohen's $d = 6.10$）。此外，第 78 回在 `Qwen2.5-7B-LoRA` 上呈现短暂局部小峰、第 79 回立即回落——核对原著可知，第 78 回包含长达千余字的《芙蓉女儿诔》与《姽婳词》骈体韵文，印证了模型对文体切换的高度敏感性。

---

### 发现二：全书 1–120 回 5 折交叉验证识别出「第 67 回」风格异常

为排除单次留出抽样的偶然性，本项目使用 `MacBERT-Large` 执行了**按章回隔离的分层 5 折交叉验证**（每折留出 24 个测试回，连早停验证均完全隔离），拼接出全书 1–120 回无泄漏 OOF 文风演变全景曲线：

<div align="center">
  <img src="outputs/figures/08_all120_chapters_5fold_drift.png" alt="全书120回5折无泄漏文风演变全景图" width="90%" />
</div>

- **未显式引入红学考据的异常定位**：在本项目的监督微调阶段，模型未被显式提供红学考据知识，且训练时第 1–80 回统一标注为类别 `0`；却在 5 折交叉验证中将**第 67 回（20 段均值 $S = 0.9639$）**识别为前 80 回中最突出的风格异常章节（紧邻的第 66 回仅 `0.0070`、第 68 回仅 `0.1820`），且该结果在 V1、V2 两次独立实验中稳定复现。
- **与红学版本考据经典结论高度呼应**：早期权威脂砚斋抄本（如庚辰本）原本缺失第 64、67 回；现行公版 120 回通行本（程高本系统）中的**第 67 回通常被认为后人补写与改写痕迹较重**。
- **原文与 5 大语言风格指纹定量对照**（原始去重语料每万字频次统计）：

| 语言风格指纹词 | 前 80 回（不含 67 回，54.5 万字） | **第 67 回（AI 揪出尖峰，8,895 字）** | 后 40 回续书（26.3 万字） |
| :--- | :---: | :---: | :---: |
| **“笑道”**（前 80 回招牌对话引语） | **38.54 次** | **10.12 次（骤降 74%）** | **7.86 次** |
| **“说道”**（平铺直叙对话引语） | 9.57 次 | **21.36 次（翻倍）** | 15.26 次 |
| **“便道”**（后 40 回高频习惯语） | 0.33 次 | **4.50 次（暴涨 13.6×）** | 3.00 次（9.1×） |
| **“且说 / 却说 / 不提”**（话本转场套话） | 2.53 次 | **13.50 次（暴涨 5.3×）** | 4.94 次（2.0×） |
| **“暂且不表” / “俗话说”** | **0 次（54.5 万字全无）** | **各出现 1 次** | 各出现 1 次 |

---

### 发现三：去人名消融稳健性与 Data-Centric AI 伪特征排查闭环（V1 → V2 → V3）

- **去人名消融表明模型判别主要依托语言风格而非人物分布**：基于 387 个手工校验红楼专名与字号别称词表，将盲测集 7,004 处人名按词长倒序统一替换为中性词 `某人` 后，三模型软融合集成 Macro-F1 仍达 **94.91%（仅微降 -1.44%）**。
- **数据清洗与表面特征排查闭环（V1 → V2 → V3）**：V1 初版中 `TextCNN` 在未见闭源 Gemini OOD 上出现异常 100% 检出率，经排查定位出旧电子书全角点号 `．`（`U+FF0E`）漏映射、原著引号 72–77% 未闭合及 143 条 `Yi-1.5` 尾注/复读脏样本。V2 **已修复已知标点编码异常，并通过统一清洗显著降低表面格式偏差**（引号未闭合率均降至 **0.0%**），V3 再通过**仅限训练集内部的后 40 回 50% 句级滑窗平衡**与 **MacBERT 全序列 Masked Mean+Max 双池化改造**，推动 MacBERT-Large 从 90.42% 跃升至 **95.55%**。
- **等长截断与全去标点补充对照验证**：针对原著与 AI 测试集均值长度仍存在约 29 字差异（443.8 字 vs 472.5 字）的情况，我们补充了两项直接核验：① 在 `src/evaluation/surface_control_ablation.py` 中对最易受表层统计影响的浅层 `TextCNN` 执行**全去标点并统一截断至 298 汉字精确等长（全 508 条零例外）**评测，其三分类 Macro-F1 依然保持 **90.35%**（原始 90.22%），AI 检出精确率 97.77%、召回率 100.00%；② 在 **30 条**来自训练阶段未见闭源模型（`Gemini`）的正样本仿写（均值仅 **439.0 字**，反向短于原著）中，`MacBERT-Large`、`Qwen2.5-7B-LoRA` 与集成模型均实现 **100.0%（30/30）的 AI 类别召回率**，且 `MacBERT-Large` 在 300 字等长截断压力测试下仍达 **92.54% Macro-F1**。

---

## 实验结果

在完全独立的 **508 条盲测集**（方案 A 按章回隔离：第 76–85 回临界区 265 条 + 全域随机 13 回 243 条，跨集章回/文本重复率 0%）及 **30 条未见闭源模型（Gemini-OOD）盲测集**上，V3 最终评估结果如下：

| 模型 | 参数量 | Accuracy | Macro-P | Macro-R | Macro-F1 | Macro-AUC | 去人名消融 F1 | 闭源 OOD AI 召回 (n=30) | 单条耗时 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TextCNN** | 2.37M | 90.75% | 92.66% | 89.92% | 90.22% | 0.9933 | 87.75% (-2.47%) | 93.3% (28/30) | **0.20** |
| **MacBERT-Large (V3 双池化)** | 325.5M | 95.67% | 95.79% | 95.42% | 95.55% | 0.9937 | 93.25% (-2.30%) | **100.0% (30/30)** | 3.25 |
| **Qwen2.5-7B-LoRA** | 7.15B (训 1.13%) | 95.08% | 95.02% | 94.92% | 94.96% | 0.9934 | 91.51% (-3.45%) | **100.0% (30/30)** | 49.43 |
| **三模型软融合集成** (`0.15/0.35/0.50`) | 集成 | **96.46%** | **96.76%** | **96.16%** | **96.35%** | **0.9980** | **94.91% (-1.44%)** | **100.0% (30/30)** | 52.89 |

> **关键子集与 OOD 统计口径说明**：在代表全书早中晚期的 13 个全域随机盲测回上，三模型软融合集成达到 **97.94% 准确率 / 97.87% Macro-F1 / 0.9996 Macro-AUC**；后 40 回单模型召回率最高为 `Qwen2.5-7B-LoRA`（**90.9%**），与 `MacBERT-Large V3`（**89.6%**）高度互补。注：OOD 集全部 30 条均为 AI 正样本，因此该指标严格定义为**在 30 条来自训练阶段未见生成模型的仿写样本上的 AI 类别召回率（30/30）**，不代表对任意规模未知模型的绝对准确率。

<details>
<summary>展开查看完整评估图表集（性能对比 · 混淆矩阵 · ROC/AUC · 去人名消融 · OOD 泛化 · 短文本压力测试）</summary>

| 多尺度性能与延迟权衡 | 数据集字数对齐与方案 A 划分 |
| :---: | :---: |
| ![模型指标与延迟对比](outputs/figures/02_model_metrics_comparison.png) | ![数据集字数分布与划分](outputs/figures/01_dataset_length_distribution.png) |

| 3×3 归一化混淆矩阵 | 多分类 One-vs-Rest ROC 曲线 |
| :---: | :---: |
| ![混淆矩阵](outputs/figures/03_confusion_matrices.png) | ![ROC曲线](outputs/figures/04_roc_curves_ovr.png) |

| 387 专名去人名消融对比 | 闭源 Gemini 跨模型 OOD 盲测 |
| :---: | :---: |
| ![去人名消融](outputs/figures/06_name_masking_ablation.png) | ![OOD跨模型检测](outputs/figures/07_ood_cross_model_detection.png) |

**短文本极限截断压力测试（100 / 200 / 300 / 500 字）**：

![短文本压力测试](outputs/figures/09_short_text_robustness.png)

</details>

---

## 系统架构图

```mermaid
flowchart TD
    subgraph S1["1. 合规数据工程与去伪清洗 (src/data)"]
        D1["公版 120 回《红楼梦》<br/>自动拉取与章回校验"] --> C1["统一去伪清洗器 clean_utils.py<br/>U+FF0E 句号修复 · 引号闭合 · 单段对齐"]
        D2["异源开源大模型批量仿写<br/>GLM-4-9B (60%) + Yi-1.5-9B (40%)"] --> C2["脏样本过滤 (剔除 143 条)<br/>& 10-gram 防抄袭校验"]
        C2 --> C1
        C1 --> SP["方案 A 按章回防泄漏划分<br/>82回训练(后40回滑窗平衡) / 15回验证 / 23回盲测"]
        D3["闭源 Gemini-OOD (n=30)<br/>+ 387 专名去人名词表"] --> SP
    end

    subgraph S2["2. 多尺度模型训练 (Colab A100 · src/models)"]
        SP --> M1["TextCNN (~2.37M)<br/>多尺度 1D-CNN · 0.20 ms"]
        SP --> M2["MacBERT-Large V3 (325.5M)<br/>Masked Mean+Max 双池化 · 3.25 ms"]
        SP --> M3["Qwen2.5-7B-LoRA (7.15B)<br/>r=32, α=64 (训 1.13%) · 49.43 ms"]
    end

    subgraph S3["3. 盲测评估与统计验证 (src/evaluation)"]
        M1 & M2 & M3 --> ENS["三模型软融合集成<br/>0.15·CNN + 0.35·MacBERT + 0.50·Qwen"]
        ENS --> EV["Acc / Macro-F1 / 混淆矩阵 / ROC-AUC<br/>临界区 Mann-Whitney U · 5折全书扫描 · 短文本压测"]
    end

    subgraph S4["4. 微服务部署与交互界面 (backend & frontend)"]
        ENS --> API["FastAPI 微服务 (backend/main.py)<br/>/api/v1/predict · /scan/{start,pause,resume,stop}"]
        API --> LOG["线程安全 JSONL 日志<br/>(outputs/logs/inference_logs.jsonl)"]
        API <--> UI["Streamlit 可视化界面 (frontend/app.py)<br/>单段实时鉴伪 · 四按钮动态扫描 · 评估看板"]
    end
```

---

## 快速开始

### 一键在 Google Colab (A100) 复现全流程

按顺序运行以下三个 Notebook 即可一键完成数据构建、三模型训练评估与公网演示部署（注：仓库为私有状态时需在 Colab 中授权对应 GitHub 账号访问）：

| 阶段 | Notebook | 核心功能 | 一键打开 |
| :---: | :--- | :--- | :---: |
| **阶段 1** | `colab/01_data_pipeline_a100.ipynb` | 公版原著清洗 + GLM-4/Yi-1.5 异源生成 + 方案 A 划分 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pjs2007/red-chamber-stylometry-ai-detector/blob/main/colab/01_data_pipeline_a100.ipynb) |
| **阶段 2** | `colab/02_train_eval_a100.ipynb` | 三尺度模型训练 + 9 张科研图 + 5 折全书扫描 + 压力测试 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pjs2007/red-chamber-stylometry-ai-detector/blob/main/colab/02_train_eval_a100.ipynb) |
| **阶段 3** | `colab/03_deploy_demo_a100.ipynb` | A100 加载全部三模型启动 FastAPI + Streamlit 个人演示录屏 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pjs2007/red-chamber-stylometry-ai-detector/blob/main/colab/03_deploy_demo_a100.ipynb) |
| **阶段 4** | `colab/04_classroom_demo_high_concurrency_a100.ipynb` | **全班高并发课堂互动版**（GPU 锁 + LRU 缓存 + 多用户会话隔离 + 30 并发压测 + 扫码二维码） | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pjs2007/red-chamber-stylometry-ai-detector/blob/main/colab/04_classroom_demo_high_concurrency_a100.ipynb) |

### 下载训练好的 V3 模型权重

轻量 `TextCNN` 权重（9.04 MB）已直接内置仓库；两个大体积 V3 模型权重托管于 **[GitHub Releases (`v1.0-weights`)](https://github.com/pjs2007/red-chamber-stylometry-ai-detector/releases/tag/v1.0-weights)**，下载后放入对应路径即可：

| 权重文件 | 大小 | 对应模型 | 放置路径 |
| :--- | :---: | :--- | :--- |
| `model_v3.pt` | 1.24 GB | MacBERT-Large V3 双池化 | `checkpoints/macbert_large/model_v3.pt` |
| `adapter_model.safetensors` | 308 MB | Qwen2.5-7B-LoRA (r=32) | `checkpoints/qwen25_7b_lora/adapter_model.safetensors` |

### 本地部署运行

```bash
# 1. 克隆仓库并安装依赖
git clone https://github.com/pjs2007/red-chamber-stylometry-ai-detector.git
cd red-chamber-stylometry-ai-detector
pip install -r requirements.txt

# 2. Windows 一键启动 FastAPI + Streamlit
start_local.bat
```

Linux / macOS 或手动双终端启动：

```bash
# 终端 1：启动 FastAPI 后端（默认端口 8000，支持 a100_live / local_hybrid / demo_replay）
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

# 终端 2：启动 Streamlit 前端（默认端口 8501）
python -m streamlit run frontend/app.py --server.port 8501
```

---

## 项目目录结构

```text
red-chamber-stylometry-ai-detector/
├── backend/                          # FastAPI 微服务层
│   ├── main.py                       # 统一推理与批量扫描控制 API 入口
│   ├── engine.py                     # 多模型加载、软融合共识与三级容错引擎
│   ├── scan_manager.py               # 线程安全异步扫描状态机 (开始/暂停/继续/停止)
│   └── logger.py                     # 结构化 JSONL 推理日志记录器
├── frontend/
│   └── app.py                        # Streamlit 三页签可视化交互前端
├── src/
│   ├── data/                         # 公版下载、章回解析、去伪清洗、异源 AI 生成与方案 A 划分
│   ├── models/                       # TextCNN (含超参对照)、MacBERT-Large V3 双池化、Qwen2.5-7B-LoRA
│   ├── evaluation/                   # 综合指标/章回级检验/9图绘制、短文本压测与等长去标点对照
│   └── utils.py                      # 配置读取与通用工具
├── colab/                            # 4 个 Colab A100 断点续跑与高并发课堂互动 Notebook
│   ├── 01_data_pipeline_a100.ipynb
│   ├── 02_train_eval_a100.ipynb
│   ├── 03_deploy_demo_a100.ipynb
│   └── 04_classroom_demo_high_concurrency_a100.ipynb
├── configs/
│   └── config.yaml                   # 全局路径、划分种子与模型超参数配置
├── checkpoints/                      # TextCNN 轻量权重及 MacBERT/Qwen 配置元数据（大权重见 Releases）
├── data/
│   ├── raw/                          # 公版 120 回原著纯文本
│   ├── lexicons/                     # 387 词条《红楼梦》专名及别称去人名词表
│   ├── ood/                          # 30 条未见闭源模型 (Gemini-OOD) 仿写盲测集
│   └── processed/                    # 方案 A 防泄漏划分后的 train/val/test/test_masked 语料
├── outputs/
│   ├── figures/                      # 全部 9 张 300-DPI 高清实验图表
│   ├── metrics/                      # 评估指标汇总 JSON/MD、预测结果与 5 折全书扫描数据
│   └── logs/                         # A100 实机落盘的 165 条 JSONL 推理日志
├── docs/assets/                      # README 演示动图与静态素材
├── requirements.txt                  # 本地部署依赖
├── requirements_colab.txt            # Colab A100 训练依赖
└── start_local.bat                   # Windows 一键启动脚本
```

---

## 研究局限性与未来工作

1. **数据表面分布残余差异与更严格去标点对照**：尽管已修复已知标点编码异常并通过统一清洗降低表面格式偏差，原著与 AI 仿写测试集之间仍存在一定均值字数差（443.8 字 vs 472.5 字）及句长/标点密度差异（仅靠长度或标点数量的简单规则即可达到 ~75%–81% 二分类准确率）。目前已在 `TextCNN` 上验证了去标点后统一截断至 298 汉字精确等长（全 508 条零例外）下性能几乎无损（90.35% F1），未来可在 GPU 环境下将 `surface_control_ablation.py` 扩展至 `MacBERT-Large` 与 `Qwen2.5-7B-LoRA` 全量对比，并在构造阶段采用更严格的等长重采样对齐。
2. **自回归大模型短文本截断衰减与自适应集成**：在 100–300 字硬截断压力测试中，双向全序列双池化 `MacBERT-Large V3` 保持了极强韧性（79.82% → 92.54%），而单向因果架构 `Qwen2.5-7B-LoRA` 因默认仅取末位单 Token 池化跌至 55.33% → 63.38%。未来将引入多长度截断训练与全序列注意力池化，并在线上推理层实现**长度自适应动态集成权重**。
3. **人机混写与多轮对抗改写检测**：当前 AI 样本覆盖 GLM-4、Yi-1.5 与闭源 Gemini 的整段生成；面对“人工精修润色 + 多轮风格对抗”的混合段落，未来需引入对抗微调并将分类粒度由段落级细化为**句子级 AI 占比定位**。
4. **古籍领域预训练迁移、字词级可解释性与端侧量化**：可进一步引入 `GuwenBERT` / `SikuRoBERTa` 跨作品验证，在前端结合注意力热力图高亮触发判定的虚词与句法片段，并对 `Qwen2.5-7B-LoRA` 执行 4-bit 量化实现消费级笔记本纯离线实时运行。

---

## 开源协议与数据合规声明

- **源代码协议**：本仓库全部原创代码基于 [MIT License](LICENSE) 开源。
- **文本语料合规**：《红楼梦》120 回通行本原著属公有领域（Public Domain）；AI 仿写语料均为本项目基于开源模型及闭源模型自主生成，不含未经授权的第三方商业文本。
- **预训练底座与权重协议**：本项目发布的微调权重（`MacBERT-Large V3` 与 `Qwen2.5-7B-LoRA`）须同时遵循其上游基座模型 `hfl/chinese-macbert-large` 与 `Qwen/Qwen2.5-7B-Instruct` 各自的 **Apache-2.0** 开源许可协议。
