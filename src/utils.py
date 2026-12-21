"""公共工具模块：配置加载、随机种子固定、JSONL 读写、中文字体配置。"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List

import numpy as np
import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config(config_path: str | Path | None = None) -> Dict[str, Any]:
    """加载 YAML 配置文件，并将相对路径解析为基于项目根目录的绝对路径。"""
    path = Path(config_path) if config_path else PROJECT_ROOT / "configs" / "config.yaml"
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def resolve_path(rel_or_abs: str | Path, base_dir: str | Path | None = None) -> Path:
    """将配置中的相对路径解析到项目根目录。"""
    p = Path(rel_or_abs)
    if p.is_absolute():
        return p
    root = Path(base_dir) if base_dir else PROJECT_ROOT
    return root / p


def seed_everything(seed: int = 42) -> None:
    """统一固定 Python、NumPy 与 PyTorch 随机种子，保障实验可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def read_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    """读取 JSONL 文件为字典列表。"""
    records: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def write_jsonl(records: Iterable[Dict[str, Any]], path: str | Path) -> int:
    """将字典序列写入 JSONL 文件，返回写入条数。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(p, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1
    return count


def append_jsonl(records: Iterable[Dict[str, Any]], path: str | Path) -> int:
    """追加写入 JSONL 文件（支持断点续传）。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(p, "a", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1
    return count


def setup_chinese_matplotlib() -> str:
    """自动配置 Matplotlib 中文字体（兼容 Windows 与 Colab Linux），杜绝中文方块乱码。"""
    import matplotlib
    import matplotlib.font_manager as fm

    candidate_font_files = [
        # Linux / Colab 常见中文字体路径
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
        # Windows 常见中文字体路径
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/simsun.ttc",
    ]
    loaded_names: List[str] = []
    for fpath in candidate_font_files:
        if os.path.exists(fpath):
            try:
                fm.fontManager.addfont(fpath)
                prop = fm.FontProperties(fname=fpath)
                loaded_names.append(prop.get_name())
            except Exception:
                pass

    preferred = loaded_names + [
        "WenQuanYi Zen Hei",
        "WenQuanYi Micro Hei",
        "Noto Sans CJK SC",
        "Microsoft YaHei",
        "SimHei",
        "PingFang SC",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    chosen = [name for name in preferred if name in available]
    if not chosen:
        chosen = ["DejaVu Sans"]

    matplotlib.rcParams["font.sans-serif"] = chosen
    matplotlib.rcParams["axes.unicode_minus"] = False
    matplotlib.rcParams["figure.dpi"] = 150
    matplotlib.rcParams["savefig.dpi"] = 300
    return chosen[0]
