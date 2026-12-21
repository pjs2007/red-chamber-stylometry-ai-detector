"""公版 120 回《红楼梦》原文自动下载、繁转简与完整性校验脚本。"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import List, Tuple

import requests

from src.utils import load_config, resolve_path


PUBLIC_DOMAIN_MIRRORS: List[Tuple[str, str]] = [
    (
        "GitHub-literature-books (简体120回)",
        "https://raw.githubusercontent.com/hankinghu/literature-books/master/%E7%BA%A2%E6%A5%BC%E6%A2%A6.txt",
    ),
    (
        "GitHub-tennessine-corpus (简体120回)",
        "https://raw.githubusercontent.com/tennessine/corpus/master/%E7%BA%A2%E6%A5%BC%E6%A2%A6.txt",
    ),
    (
        "GitHub-words-mining (简体120回)",
        "https://raw.githubusercontent.com/elephantnose/words-mining/master/hongloumeng.txt",
    ),
    (
        "Project Gutenberg #24264 (公版繁体兜底)",
        "https://www.gutenberg.org/files/24264/24264-0.txt",
    ),
]


def _decode_bytes(raw: bytes) -> str:
    """自动识别常见中文编码。"""
    for enc in ("utf-8-sig", "utf-8", "gb18030", "gbk", "big5"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="ignore")


def _convert_traditional_if_needed(text: str) -> str:
    """检测是否为繁体版本；若为繁体则自动转换为简体中文。"""
    trad_hits = sum(text.count(ch) for ch in ("寶玉", "黛玉", "賈母", "鳳姐", "紅樓夢", "回目"))
    simp_hits = sum(text.count(ch) for ch in ("宝玉", "贾母", "凤姐", "红楼梦"))
    if trad_hits > simp_hits * 1.5 and text.count("寶玉") > 100:
        try:
            from opencc import OpenCC

            print("🔄 检测到公版繁体本，正在使用 OpenCC 自动转换为规范简体中文...")
            cc = OpenCC("t2s")
            return cc.convert(text)
        except ImportError:
            print("⚠️ 未安装 opencc-python-reimplemented，保留原编码文本。")
    return text


def _strip_gutenberg_wrapper(text: str) -> str:
    """移除 Project Gutenberg 英文版权声明首尾页眉页脚。"""
    start_m = re.search(r"\*\*\*\s*START OF .*?\*\*\*", text, flags=re.IGNORECASE)
    if start_m:
        text = text[start_m.end() :]
    end_m = re.search(r"\*\*\*\s*END OF .*?\*\*\*", text, flags=re.IGNORECASE)
    if end_m:
        text = text[: end_m.start()]
    return text.strip()


def validate_hongloumeng_text(text: str) -> Tuple[bool, str]:
    """快速验证文本是否为完整的 120 回《红楼梦》原文。"""
    if len(text) < 550_000:
        return False, f"文本总字数仅 {len(text):,}，疑似残缺本（完整120回通常 > 650,000 字）"
    has_ch1 = bool(re.search(r"第[一1〇零]+回", text))
    has_ch80 = bool(re.search(r"第(?:八十|80)回", text))
    has_ch120 = bool(re.search(r"第(?:一百二十|一二〇|一二零|百二十|120)回", text))
    if not (has_ch1 and has_ch80 and has_ch120):
        return False, f"关键回目标记缺失 (第1回:{has_ch1}, 第80回:{has_ch80}, 第120回:{has_ch120})"
    if text.count("宝玉") < 1500:
        return False, f"核心人物频次异常（'宝玉'仅出现 {text.count('宝玉')} 次）"
    return True, f"校验通过！总字符数 {len(text):,}，'宝玉' 出现 {text.count('宝玉')} 次"


def ensure_hongloumeng_raw(output_path: Path | None = None, force: bool = False) -> Path:
    """确保本地存在校验通过的 120 回公版《红楼梦》UTF-8 简体纯文本。"""
    cfg = load_config()
    target = Path(output_path) if output_path else resolve_path(cfg["paths"]["raw_novel"])
    target.parent.mkdir(parents=True, exist_ok=True)

    if target.exists() and not force:
        existing = _decode_bytes(target.read_bytes())
        existing = _convert_traditional_if_needed(existing)
        ok, msg = validate_hongloumeng_text(existing)
        if ok:
            print(f"✅ 已检测到本地有效原文：{target} ({msg})")
            target.write_text(existing, encoding="utf-8")
            return target
        print(f"⚠️ 本地文件未通过完整性校验（{msg}），尝试重新下载公版原文...")

    errors: List[str] = []
    for name, url in PUBLIC_DOMAIN_MIRRORS:
        print(f"⬇️ 正在尝试下载公版《红楼梦》：{name} ...")
        try:
            resp = requests.get(url, timeout=45, headers={"User-Agent": "Mozilla/5.0"})
            resp.raise_for_status()
            text = _decode_bytes(resp.content)
            text = _strip_gutenberg_wrapper(text)
            text = _convert_traditional_if_needed(text)
            ok, msg = validate_hongloumeng_text(text)
            if ok:
                target.write_text(text, encoding="utf-8")
                print(f"✅ 下载并校验成功！来源：{name} | {msg}")
                print(f"📁 已保存至：{target}")
                return target
            errors.append(f"{name}: {msg}")
        except Exception as exc:
            errors.append(f"{name}: {exc}")

    detail = "\n  - ".join(errors)
    raise RuntimeError(
        "所有公版镜像自动下载均失败。请手动下载任意 120 回简体 UTF-8 《红楼梦.txt》并放至 "
        f"{target} 后重试。\n详细日志：\n  - {detail}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="自动下载并校验公版 120 回《红楼梦》原文")
    parser.add_argument("--output", type=str, default=None, help="保存路径（默认读取 config.yaml）")
    parser.add_argument("--force", action="store_true", help="忽略本地文件强制重新下载")
    args = parser.parse_args()
    ensure_hongloumeng_raw(args.output, force=args.force)


if __name__ == "__main__":
    main()
