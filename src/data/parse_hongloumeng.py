"""《红楼梦》120 回自动分回、目录剔除、去伪特征清洗与自然句边界切分脚本。"""

from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

from src.data.clean_utils import clean_text, compute_text_surface_stats, split_sentences
from src.utils import load_config, resolve_path, write_jsonl


_CN_DIGIT = {
    "零": 0,
    "〇": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}

# 匹配行首回目标题：第一回 ... / 第001回 ... / 第百二十回 ...
_CHAPTER_HEADING_RE = re.compile(
    r"(?m)^\s*[【\[（(]?\s*第\s*([一二三四五六七八九十百零〇廿卅两\d]{1,6})\s*回\b[^\n]*$"
)


def parse_chinese_chapter_num(token: str) -> int | None:
    """将中文或阿拉伯章节号稳定解析为 1..120 整数。"""
    token = token.strip()
    if token.isdigit():
        num = int(token)
        return num if 1 <= num <= 120 else None

    # 纯位值写法，如“一二〇”、“一零八”
    if all(ch in _CN_DIGIT for ch in token) and len(token) >= 2:
        val = int("".join(str(_CN_DIGIT[ch]) for ch in token))
        return val if 1 <= val <= 120 else None

    token = token.replace("廿", "二十").replace("卅", "三十")
    total = 0
    current = 0
    for ch in token:
        if ch in _CN_DIGIT:
            current = _CN_DIGIT[ch]
        elif ch == "百":
            total += (current if current > 0 else 1) * 100
            current = 0
        elif ch == "十":
            total += (current if current > 0 else 1) * 10
            current = 0
        else:
            return None
    total += current
    return total if 1 <= total <= 120 else None


def split_into_chapters(raw_text: str) -> Dict[int, str]:
    """从全本纯文本中稳健切分第 1–120 回正文，自动剔除卷首目录与回目标题。"""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    matches = list(_CHAPTER_HEADING_RE.finditer(text))
    if len(matches) < 100:
        raise ValueError(f"仅识别到 {len(matches)} 个回目标记，请检查原文格式是否为标准 120 回分章本。")

    # 若同一章回在“目录”和“正文”各出现一次，保留正文长度最长的一段
    chapter_candidates: Dict[int, List[str]] = defaultdict(list)
    for i, m in enumerate(matches):
        ch_num = parse_chinese_chapter_num(m.group(1))
        if ch_num is None:
            continue
        body_start = m.end()
        body_end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[body_start:body_end].strip()
        chapter_candidates[ch_num].append(body)

    chapters: Dict[int, str] = {}
    for ch_num in range(1, 121):
        cands = chapter_candidates.get(ch_num, [])
        if not cands:
            continue
        best = max(cands, key=len)
        # 过滤仅有目录标题行而无正文的残片
        if len(clean_text(best)) >= 500:
            chapters[ch_num] = best

    missing = [c for c in range(1, 121) if c not in chapters]
    if missing:
        raise ValueError(f"分回校验失败！缺失以下 {len(missing)} 回：{missing[:15]}")
    return chapters


def chunk_chapter_sentences(
    chapter_text: str,
    min_chars: int = 350,
    max_chars: int = 500,
    target_chars: int = 430,
) -> List[str]:
    """将单回正文按完整自然句边界打包为 [min_chars, max_chars] 纯文本切片。"""
    sentences = split_sentences(chapter_text)
    chunks: List[str] = []
    buf: List[str] = []
    buf_len = 0

    for sent in sentences:
        s_len = len(sent)
        if s_len == 0:
            continue

        # 极端长句安全切分（罕见）
        if s_len > max_chars:
            if buf_len >= min_chars:
                chunks.append("".join(buf))
            buf, buf_len = [], 0
            # 按逗号分块
            sub_parts = re.findall(r"[^，；]+[，；]?", sent)
            sub_buf, sub_len = [], 0
            for sp in sub_parts:
                if sub_len + len(sp) > max_chars and sub_len >= min_chars:
                    chunks.append("".join(sub_buf))
                    sub_buf, sub_len = [sp], len(sp)
                else:
                    sub_buf.append(sp)
                    sub_len += len(sp)
            if sub_len >= min_chars:
                chunks.append("".join(sub_buf))
            continue

        if buf_len + s_len <= max_chars:
            buf.append(sent)
            buf_len += s_len
            if buf_len >= target_chars:
                chunks.append("".join(buf))
                buf, buf_len = [], 0
        else:
            if buf_len >= min_chars:
                chunks.append("".join(buf))
                buf, buf_len = [sent], s_len
            else:
                # 当前缓冲尚不足 min_chars，但加下一句会超出 max_chars：优先凑近 max_chars 或顺延
                combined = "".join(buf) + sent
                # 从后往前找逗号切开，确保句子完整自然
                cut = combined.rfind("，", min_chars, max_chars)
                if cut != -1:
                    chunks.append(combined[:cut] + "。")
                    rem = combined[cut + 1 :]
                    buf, buf_len = ([rem], len(rem)) if rem else ([], 0)
                else:
                    buf, buf_len = [sent], s_len

    # 尾段若达到最小长度则保留
    if min_chars <= buf_len <= max_chars:
        chunks.append("".join(buf))

    return [c for c in chunks if min_chars <= len(c) <= max_chars]


def chunk_chapter_sentences_overlap(
    chapter_text: str,
    min_chars: int = 350,
    max_chars: int = 500,
    target_chars: int = 430,
    stride_ratio: float = 0.5,
) -> List[str]:
    """仅用于训练集少数类（后40回）的句级 50% 重叠滑动窗口切分，缓解类别不平衡。"""
    sentences = split_sentences(chapter_text)
    if not sentences:
        return []
    chunks: List[str] = []
    i = 0
    n = len(sentences)
    while i < n:
        buf: List[str] = []
        buf_len = 0
        j = i
        while j < n:
            s = sentences[j]
            if buf_len + len(s) <= max_chars:
                buf.append(s)
                buf_len += len(s)
                j += 1
                if buf_len >= target_chars:
                    break
            else:
                break
        if min_chars <= buf_len <= max_chars:
            chunks.append("".join(buf))
        consumed = max(1, j - i)
        step = max(1, int(round(consumed * stride_ratio)))
        i += step
    return chunks


def parse_novel_to_chunks(
    raw_path: Path | None = None,
    output_path: Path | None = None,
    config_path: Path | None = None,
) -> List[Dict]:
    """主入口：读取 120 回原文并导出标准化 JSONL 切片。"""
    cfg = load_config(config_path)
    raw_file = Path(raw_path) if raw_path else resolve_path(cfg["paths"]["raw_novel"])
    out_file = Path(output_path) if output_path else resolve_path(cfg["paths"]["novel_chunks"])
    min_c = int(cfg["data"]["min_chars"])
    max_c = int(cfg["data"]["max_chars"])
    target_c = int(cfg["data"]["target_chars"])

    raw_text = raw_file.read_text(encoding="utf-8")
    chapters = split_into_chapters(raw_text)

    records: List[Dict] = []
    for ch_num in range(1, 121):
        chunks = chunk_chapter_sentences(
            chapters[ch_num],
            min_chars=min_c,
            max_chars=max_c,
            target_chars=target_c,
        )
        label = 0 if ch_num <= 80 else 1
        source_tag = "original_front80" if label == 0 else "original_back40"
        for idx, text in enumerate(chunks, start=1):
            records.append(
                {
                    "id": f"hlm_ch{ch_num:03d}_{idx:03d}",
                    "label": label,
                    "chapter": ch_num,
                    "chunk_idx": idx,
                    "source_model": source_tag,
                    "prompt_mode": "original",
                    "char_len": len(text),
                    "text": text,
                }
            )

    write_jsonl(records, out_file)

    front = [r["text"] for r in records if r["label"] == 0]
    back = [r["text"] for r in records if r["label"] == 1]
    print(f"✅ 原著 120 回解析切分完成！总计 {len(records)} 条切片 -> {out_file}")
    print("   前80回统计：", compute_text_surface_stats(front))
    print("   后40回统计：", compute_text_surface_stats(back))
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="切分并清洗公版 120 回《红楼梦》原文")
    parser.add_argument("--raw", type=str, default=None, help="原文路径")
    parser.add_argument("--output", type=str, default=None, help="输出 JSONL 路径")
    args = parser.parse_args()
    parse_novel_to_chunks(args.raw, args.output)


if __name__ == "__main__":
    main()
