"""统一去伪特征文本清洗、句边界截断、脏样本检测与去人名消融工具（V2 彻底去伪版）。

所有三类样本（前80回、后40回、AI仿写）及线上推理输入均必须通过本模块的 clean_text，
严格消除：
  1) 全角实心点句号 `．` (U+FF0E) 缺失导致的原著/AI句号密度差异；
  2) `“..."` 混用导致的引号未闭合错位；
  3) 半全角标点、引号样式、换行分段、校注符号与 LLM 尾注自白/复读污染。
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Tuple


# 常见 LLM 元前缀（注意先剥离思维链标签，再剥离“好的，以下为您续写：”等前缀）
_LLM_PREFIX_PATTERNS = [
    re.compile(r"<think>.*?</think>", flags=re.DOTALL),
    re.compile(r"^\s*【[^】]{1,20}】\s*"),
    re.compile(r"^\s*第[一二三四五六七八九十百零〇\d]+回[^\n]{0,40}\n+"),
    re.compile(r"^\s*(好的|当然|没问题|下面|以下|这便|谨按|续写|仿写|改写|扩写)[^\n。！？]{0,30}[：:]\s*"),
]

# LLM 尾部自白与元说明检测（防止 Yi/GLM 偶尔在文末追加提示词解释）
_LLM_META_POLLUTION_RE = re.compile(
    r"请注意|符合要求|本文段|此段落|用户请求|红楼梦原文|现代汉语|自主创作|字之间|"
    r"自然段|以下是按照|创作限制|字数在|以上内容|创作说明|纯文本正文|原著的句子|"
    r"保持了红楼梦|遵循了您的要求|模拟了红楼梦|作为一个人工智能|作为AI"
)

# 连续异常标点爆发（如 “：，“”。，。；：”）
_DEGENERATE_PUNCT_RE = re.compile(r"[，。！？：；、“”]{4,}")

# 校注括号清理（如 [1]、〔甲戌本...〕、（注：...））
_NOTE_PATTERNS = [
    re.compile(r"\[\d+\]"),
    re.compile(r"〔[^〕]{1,80}〕"),
    re.compile(r"【[^】]{1,80}】"),
    re.compile(r"（[^（）]{1,40}(?:注|校|本|云|评|批|按)[^（）]{0,40}）"),
    re.compile(r"\([^()]{1,40}\)"),
]

# 半角/旧版异体标点 -> 统一规范全角中文标点映射表（关键：包含 U+FF0E 全角实心点 `．` -> `。`）
_HALF_TO_FULL = str.maketrans(
    {
        ",": "，",
        ".": "。",
        "\uff0e": "。",  # 全角实心点 ．（旧版公版电子书核心句号）
        "\u2024": "。",
        "\uff61": "。",
        "?": "？",
        "!": "！",
        ":": "：",
        ";": "；",
        "「": "“",
        "」": "”",
        "『": "“",
        "』": "”",
        "‘": "“",
        "’": "”",
        "＇": "",
        "＂": '"',
        "﹑": "、",
        "､": "、",
        "·": "",
    }
)

# 仅保留规范汉字与统一全角标点集合，彻底杜绝字符集泄漏
_ALLOWED_CHAR_RE = re.compile(r"[^\u4e00-\u9fff，。！？：；、“”……——]")
_SENTENCE_END_CHARS = set("。！？")


def _normalize_mixed_quotes_line(line: str) -> str:
    """按行级状态机智能配对混合引号（如 `“...？"` 与 `"..."`），杜绝引号反转与未闭合。"""
    out: List[str] = []
    in_quote = False
    for ch in line:
        if ch == "“":
            out.append("“")
            in_quote = True
        elif ch == "”":
            out.append("”")
            in_quote = False
        elif ch == '"':
            if in_quote:
                out.append("”")
                in_quote = False
            else:
                out.append("“")
                in_quote = True
        else:
            out.append(ch)
    return "".join(out)


def _normalize_quotes_multiline(text: str) -> str:
    """逐行重置引号状态机，避免某一段偶发漏引号连锁污染整回文本。"""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    return "\n".join(_normalize_mixed_quotes_line(ln) for ln in lines)


def clean_text(text: str) -> str:
    """三类样本与推理入口共用的严格去伪特征清洗函数。"""
    if not text:
        return ""

    s = text.strip()
    # 1. 剥离思维链标签、Markdown 与 LLM 提示前缀
    s = re.sub(r"```[a-zA-Z]*", "", s).replace("```", "")
    s = s.replace("**", "").replace("__", "").replace("###", "").replace("##", "").replace("#", "")
    for pat in _LLM_PREFIX_PATTERNS:
        s = pat.sub("", s)

    # 2. 清理校注与括号备注
    for pat in _NOTE_PATTERNS:
        s = pat.sub("", s)

    # 3. 统一省略号、破折号与全角中文标点（先处理多点省略号，再映射单点 `．` -> `。`）
    s = re.sub(r"\.{3,}|．{2,}|。{2,}|…+", "……", s)
    s = re.sub(r"-{2,}|—+", "——", s)
    s = s.translate(_HALF_TO_FULL)

    # 4. 在合并换行前按段逐行配对混合引号（修复原著 `“...？"` -> `“...？”`）
    s = _normalize_quotes_multiline(s)

    # 5. 彻底移除换行、制表符与空格，统一为单段纯文本
    s = re.sub(r"[\r\n\t\u3000\s]+", "", s)

    # 6. 仅保留规范汉字与统一标点集合
    s = _ALLOWED_CHAR_RE.sub("", s)

    # 7. 压缩异常连续重复标点，修复 `。”` / `？”` 前后顺序与孤立首标点
    s = re.sub(r"([，。！？：；、])\1+", r"\1", s)
    s = re.sub(r"^[，。！？：；、”]+", "", s)

    return s.strip()


def repair_chunk_quotes(text: str) -> str:
    """修正切片首尾偶发的未闭合孤立引号，保持三类文本引号闭合度完全对齐。"""
    if not text:
        return text
    s = text
    # 清理最开头孤立右引号或最末尾孤立左引号
    if s.startswith("”"):
        s = s.lstrip("”")
    if s.endswith("“"):
        s = s.rstrip("“")
    # 扫描未闭合层级，若末尾仍有一层未闭合引号且文本以句末标点收尾，则补全右引号
    depth = 0
    rebuilt: List[str] = []
    for ch in s:
        if ch == "“":
            if depth > 0:
                # 嵌套或前一句遗漏闭合，先闭合前一层
                rebuilt.append("”")
                depth = 0
            rebuilt.append("“")
            depth = 1
        elif ch == "”":
            if depth > 0:
                rebuilt.append("”")
                depth = 0
            # 丢弃无对应左引号的孤立右引号
        else:
            rebuilt.append(ch)
    if depth > 0:
        rebuilt.append("”")
    return "".join(rebuilt)


def is_dirty_ai_sample(text: str) -> Tuple[bool, str]:
    """检测 AI 仿写样本是否包含 LLM 自白尾注、标点崩坏或内部大段复读。"""
    if _LLM_META_POLLUTION_RE.search(text):
        return True, "llm_meta_talk"
    if _DEGENERATE_PUNCT_RE.search(text):
        return True, "degenerate_punct"
    # 检测内部 35 字子串重复（模型退化复读）
    seen: set[str] = set()
    for i in range(0, len(text) - 35, 10):
        sub = text[i : i + 35]
        if sub in seen:
            return True, "internal_repetition"
        seen.add(sub)
    return False, "ok"


def trim_to_length_window(
    text: str,
    min_chars: int = 350,
    max_chars: int = 500,
) -> str | None:
    """在自然句末边界（。！？及紧随其后的”）将文本规整至 [min_chars, max_chars]。"""
    s = repair_chunk_quotes(clean_text(text))
    if len(s) < min_chars:
        return None
    if len(s) <= max_chars:
        return s

    best_end = -1
    upper = min(len(s), max_chars)
    for idx in range(upper - 1, min_chars - 1, -1):
        if s[idx] in _SENTENCE_END_CHARS:
            end_pos = idx + 1
            if end_pos < len(s) and s[end_pos] == "”" and end_pos + 1 <= max_chars:
                end_pos += 1
            best_end = end_pos
            break

    if best_end != -1 and min_chars <= best_end <= max_chars:
        return repair_chunk_quotes(s[:best_end])

    for idx in range(upper - 1, min_chars - 1, -1):
        if s[idx] in ("，", "；"):
            return repair_chunk_quotes(s[:idx] + "。")

    return None


def split_sentences(text: str) -> List[str]:
    """按中文句末标点（含紧随的右引号）切分完整句子，保留标点。"""
    s = clean_text(text)
    if not s:
        return []
    parts = re.findall(r"[^。！？]+[。！？]+”?", s)
    covered = sum(len(p) for p in parts)
    if covered < len(s):
        tail = s[covered:].strip()
        if tail:
            parts.append(tail)
    return [p for p in parts if p]


def char_ngrams(text: str, n: int = 8) -> set[str]:
    """提取字符 n-gram 集合，用于检测 AI 样本与原著是否存在大段抄袭重叠。"""
    if len(text) < n:
        return set()
    return {text[i : i + n] for i in range(len(text) - n + 1)}


def max_overlap_ratio(candidate: str, reference_ngrams: set[str], n: int = 10) -> float:
    """计算候选文本的 n-gram 在参考语料中的命中比例，防止原著片段泄漏至 AI 类。"""
    grams = char_ngrams(candidate, n=n)
    if not grams:
        return 0.0
    hits = sum(1 for g in grams if g in reference_ngrams)
    return hits / len(grams)


class CharacterNameMasker:
    """《红楼梦》专有姓名及高频别称消融替换器（按词长倒序匹配，替换为自然中性词“某人”）。"""

    def __init__(self, lexicon_path: str | Path, mask_token: str | None = None) -> None:
        with open(lexicon_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        raw_names: List[str] = payload.get("characters", [])
        self.mask_token: str = mask_token or payload.get("mask_token", "某人")
        unique_names = sorted({n.strip() for n in raw_names if n.strip()}, key=len, reverse=True)
        self.names = unique_names
        escaped = [re.escape(name) for name in unique_names]
        self._pattern = re.compile("|".join(escaped)) if escaped else None

    def mask(self, text: str) -> Tuple[str, int]:
        """返回 (替换后文本, 替换次数)。"""
        if not self._pattern or not text:
            return text, 0
        masked, count = self._pattern.subn(self.mask_token, text)
        return masked, count


def compute_text_surface_stats(texts: List[str]) -> Dict[str, float]:
    """统计一组样本的字数、标点密度、句号密度与引号闭合度，用于严格去伪特征质检。"""
    if not texts:
        return {}
    lengths = [len(t) for t in texts]
    punct_set = set("，。！？：；、“”……——")
    punct_ratios = [sum(1 for c in t if c in punct_set) / max(len(t), 1) for t in texts]
    quote_ratios = [sum(1 for c in t if c in ("“", "”")) / max(len(t), 1) for t in texts]
    period_counts = [t.count("。") for t in texts]
    comma_counts = [t.count("，") for t in texts]
    unbalanced_quotes = sum(1 for t in texts if t.count("“") != t.count("”"))
    return {
        "count": len(texts),
        "len_mean": round(sum(lengths) / len(lengths), 2),
        "len_min": min(lengths),
        "len_max": max(lengths),
        "period_mean": round(sum(period_counts) / len(period_counts), 2),
        "comma_mean": round(sum(comma_counts) / len(comma_counts), 2),
        "punct_ratio_mean": round(sum(punct_ratios) / len(punct_ratios), 4),
        "quote_ratio_mean": round(sum(quote_ratios) / len(quote_ratios), 4),
        "unbalanced_quote_rate": round(unbalanced_quotes / len(texts), 4),
    }
