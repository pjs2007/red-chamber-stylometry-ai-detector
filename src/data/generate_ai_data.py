"""Colab A100 异源开源大模型批量仿写生成器（零 API 成本、断点续传、零 vLLM 依赖冲突）。

使用与分类微调模型 Qwen2.5-7B 完全异源的开源中文大模型：
  - zai-org/GLM-4-9B-0414 (60%)
  - 01-ai/Yi-1.5-9B-Chat  (40%)
基于原著 1–120 回真实章回锚定，混合生成续写型、改写扩写型与拟真新场景三类仿写样本，
并严格过滤原著抄袭重叠与字数窗口，每批次实时增量落盘以支持 Colab 断连续跑。
"""

from __future__ import annotations

import argparse
import gc
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

from tqdm import tqdm

from src.data.clean_utils import (
    char_ngrams,
    clean_text,
    is_dirty_ai_sample,
    max_overlap_ratio,
    trim_to_length_window,
)
from src.utils import append_jsonl, load_config, read_jsonl, resolve_path, seed_everything


NEW_SCENE_PROMPTS: List[str] = [
    "秋深微雨，大观园海棠初残，众姊妹聚于藕香榭品蟹吃茶，彼此打趣作诗，写一段细致的对话与神态。",
    "冬日雪霁，贾母带众人在芦雪广围炉烤鹿肉，丫鬟婆子往来伺候，笑语喧哗，写一段热闹的日常场景。",
    "春日午后，怡红院中海棠盛开，丫鬟们一边做针线一边闲话园中近事，宝玉午睡初醒插科打诨。",
    "夏夜微风，潇湘馆竹影摇窗，黛玉灯下翻阅旧诗卷，紫鹃端来参汤轻声劝慰早歇。",
    "元宵佳节，荣国府花厅张灯结彩，众人猜灯谜行酒令，凤姐在旁说笑凑趣，令老太太开怀大笑。",
    "仲秋将至，园中桂花初绽，探春与宝钗商议重整海棠诗社章程，兼议丫鬟月钱与园中开销。",
    "清早薄雾，刘姥姥进大观园辞行前与平儿、周瑞家的拉家常，既带乡野朴实又见大族礼数。",
    "暮春落花，沁芳桥畔风吹桃瓣满溪，两个小丫鬟嘀咕各房近日的琐碎体己与赏赐，被路过的婆子喝住。",
    "初冬添炭，凤姐在院中查点账册与各房月例炭斤，一面算盘打得飞快，一面数落管事媳妇敷衍塞责。",
    "端阳午日，园里挂菖蒲艾草，众人在凉亭分食粽子与冰镇酸梅汤，湘云爽快说笑，引得众人拍手。",
    "深秋夜冷，蘅芜苑内烛火安宁，宝钗一面理线一面劝慰前来闲坐的湘云，言语温和老成。",
    "清明踏青，园中小厮与丫鬟放风筝，线断筝飞，众人仰望嬉笑，引出一番关于去留聚散的闲谈。",
    "七夕乞巧，几个小丫鬟在月下穿针乞巧，互相笑闹攀比谁的手巧，晴雯在廊下听见笑着打趣她们。",
    "重阳登高，老太太念着年岁大了不便远行，便命在园中高亭摆席赏菊，各房媳妇姑娘轮番奉茶献寿。",
    "腊月祭灶，宁荣两府采办年货，庄头送来各色野味瓜果与银钱账单，贾珍与贾琏议论年景渐不如前。",
    "残冬寒夜，园中渐显冷落，几个老嬷嬷守在门房烘火，私下叹息如今府里光景与从前不可同日而语。",
    "春日病起，宝玉在院中散步，偶遇惜春独坐廊下描画大观园图，二人谈起画中亭台与世事无常。",
    "夏雨初歇，芭蕉滴翠，李纨带着贾兰在稻香村读诗习字，探春过来送新摘的莲蓬，顺道叙些家常。",
    "秋晚赏月，贾政难得清闲，在书房邀几位清客相公评诗论字，又叫来宝玉考问功课，父子神色迥异。",
    "岁末除夕，宗祠祭祖方毕，各房按礼制行礼领压岁钱，烛影摇红之下既见威仪又隐约透出疲惫。",
    "初夏剪芍药，园中姑娘们摘花插瓶，各自评论花色高下，黛玉含笑调侃，宝钗从容化解。",
    "冬夜围炉听戏，戏台上传来昆曲笛声，台下女眷低语评点旦角身段，凤姐借戏文打趣众人。",
    "暮秋收租，赖大与林之孝向王夫人回禀外头田庄收成与银库周转，王夫人听罢暗自蹙眉。",
    "清晨问安，众姊妹齐聚贾母上房请安，恰逢外头送来江南新贡的茶饼与绸缎，贾母随手分派各房。",
]

SYSTEM_PROMPT = (
    "你是一位精通清代白话章回小说的古典文学作家。你的任务是根据给定提示创作一段纯正的《红楼梦》风格段落。\n"
    "严格要求：\n"
    "1. 只输出小说正文内容本身，绝对不要输出任何标题、回目标记、开场白、说明、注脚或结束语。\n"
    "2. 全文合并为一个自然段，不要分段、不要换行、不要使用 Markdown 符号。\n"
    "3. 严格控制字数在 400 到 480 个汉字之间，以完整句号、问号或感叹号收尾。\n"
    "4. 必须使用纯正的古典半文言白话叙事口吻，贴合人物身份与生活细节，严禁出现现代网络用语或现代书面语。\n"
    "5. 严禁照抄原著已有的完整句子，必须全部自行创作。"
)


def build_generation_tasks(
    novel_records: List[Dict[str, Any]],
    cfg: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """按 1–120 回比例与方案配置构建确定性的 AI 仿写生成任务队列。"""
    seed = int(cfg["project"]["seed"])
    rng = random.Random(seed)
    ai_cfg = cfg["data"]["ai_generation"]
    target_total = int(ai_cfg["target_total_samples"])
    generators = ai_cfg["generators"]

    by_chapter: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for rec in novel_records:
        by_chapter[int(rec["chapter"])].append(rec)

    # 按测试章节与训练章节合理分配每回目标条数：确保每个测试章回（含76-85临界区）至少有 9-12 条对应 AI 仿写
    split_cfg = cfg["data"]["split"]
    critical_set = set(split_cfg["critical_chapters"])

    # 先按每回原著切片占比分配，再确保每回至少 6 条、临界区每回至少 10 条
    total_novel = len(novel_records)
    chapter_quota: Dict[int, int] = {}
    for ch in range(1, 121):
        n_ch = len(by_chapter[ch])
        raw_q = max(6, round(target_total * (n_ch / max(total_novel, 1))))
        if ch in critical_set:
            raw_q = max(raw_q, 10)
        chapter_quota[ch] = raw_q

    # 归一化至接近 target_total
    curr_sum = sum(chapter_quota.values())
    if curr_sum != target_total:
        non_crit = [c for c in range(1, 121) if c not in critical_set]
        rng.shuffle(non_crit)
        diff = target_total - curr_sum
        step = 1 if diff > 0 else -1
        for i in range(abs(diff)):
            ch = non_crit[i % len(non_crit)]
            if chapter_quota[ch] + step >= 5:
                chapter_quota[ch] += step

    # 为每条任务分配 prompt_mode（40% continuation / 40% rewrite / 20% new_scene）和生成模型
    tasks: List[Dict[str, Any]] = []
    mode_weights = ai_cfg["prompt_modes"]
    modes = list(mode_weights.keys())
    weights = [float(mode_weights[m]) for m in modes]

    # 按比例切分任务给各个异源生成器
    all_specs: List[Tuple[int, int, str]] = []
    for ch in range(1, 121):
        q = chapter_quota[ch]
        for idx in range(1, q + 1):
            mode = rng.choices(modes, weights=weights, k=1)[0]
            all_specs.append((ch, idx, mode))

    rng.shuffle(all_specs)
    gen_boundaries: List[Tuple[int, Dict[str, Any]]] = []
    acc = 0
    for g_idx, g in enumerate(generators):
        if g_idx == len(generators) - 1:
            end = len(all_specs)
        else:
            end = acc + round(len(all_specs) * float(g["ratio"]))
        gen_boundaries.append((end, g))
        acc = end

    for global_i, (ch, idx, mode) in enumerate(all_specs):
        chosen_gen = generators[-1]
        for boundary, g in gen_boundaries:
            if global_i < boundary:
                chosen_gen = g
                break

        ch_chunks = by_chapter[ch]
        anchor_rec = rng.choice(ch_chunks)
        anchor_text = anchor_rec["text"]
        era_hint = (
            "盛极之时大观园繁华日常、笔致细腻清雅"
            if ch <= 80
            else "家运渐衰、人事萧索、语调偏平实沉郁"
        )

        if mode == "continuation":
            seed_excerpt = anchor_text[:95]
            user_prompt = (
                f"下面是一段《红楼梦》第{ch}回风格的引子（时代氛围：{era_hint}）：\n"
                f"“{seed_excerpt}”\n"
                "请你顺着这段语境与人物神态，完全用自己的语言往下续写 420–470 字的后续情节与对话。"
                "注意：不要重复上面引子中的任何原句，直接从下一句开始写，合并为一个自然段，只输出纯文本正文。"
            )
        elif mode == "rewrite":
            # 抽取头尾局部短语作为场景线索，避免整段照抄
            clue = anchor_text[:40] + "……" + anchor_text[len(anchor_text) // 2 : len(anchor_text) // 2 + 35]
            user_prompt = (
                f"请参考《红楼梦》第{ch}回的人物气氛与叙事背景（氛围提示：{era_hint}；局部情境线索：{clue}），"
                "用完全原创的笔法重新编织并描写一场 420–470 字的相近生活场景与人物对答。"
                "切勿照抄原著文句，合并为一个自然段，只输出纯文本正文。"
            )
        else:
            scene = rng.choice(NEW_SCENE_PROMPTS)
            user_prompt = (
                f"请以《红楼梦》第{ch}回前后的时代氛围（{era_hint}）为背景，围绕以下场景进行古典白话小说创作：\n"
                f"{scene}\n"
                "要求字数严格控制在 420–470 字，合并为一个自然段，只输出纯文本正文。"
            )

        tasks.append(
            {
                "task_id": f"ai_ch{ch:03d}_{idx:03d}",
                "chapter": ch,
                "prompt_mode": mode,
                "generator_name": chosen_gen["name"],
                "model_id": chosen_gen["model_id"],
                "trust_remote_code": bool(chosen_gen.get("trust_remote_code", False)),
                "user_prompt": user_prompt,
            }
        )

    tasks.sort(key=lambda x: (x["generator_name"], x["chapter"], x["task_id"]))
    return tasks


def _load_hf_generator(model_id: str, trust_remote_code: bool = False):
    """在 A100 上加载 BF16 原生 Transformers 因果语言模型（零 vLLM 冲突）。"""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"🚀 正在加载异源生成模型：{model_id} (BF16)...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        trust_remote_code=trust_remote_code,
        padding_side="left",
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=trust_remote_code,
    )
    model.eval()
    return tokenizer, model


def _format_chat_prompt(tokenizer, user_prompt: str) -> str:
    """将 system + user 指令渲染为模型标准对话模板。"""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    except Exception:
        return f"{SYSTEM_PROMPT}\n\n用户请求：{user_prompt}\n\n正文："


def _batch_generate_texts(
    tokenizer,
    model,
    prompts: List[str],
    max_new_tokens: int = 640,
    temperature: float = 0.85,
    top_p: float = 0.92,
) -> List[str]:
    """批处理左填充生成，最大化利用 Colab A100 吞吐量。"""
    import torch

    rendered = [_format_chat_prompt(tokenizer, p) for p in prompts]
    inputs = tokenizer(
        rendered,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=1024,
    ).to(model.device)
    prompt_len = inputs["input_ids"].shape[1]

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            min_new_tokens=360,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=1.08,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    gen_ids = outputs[:, prompt_len:]
    return tokenizer.batch_decode(gen_ids, skip_special_tokens=True)


def run_ai_generation(
    config_path: str | Path | None = None,
    limit: int | None = None,
    max_retries: int = 2,
) -> Path:
    """全自动断点续传执行两款异源开源模型的批量仿写生成。"""
    import torch

    cfg = load_config(config_path)
    seed_everything(int(cfg["project"]["seed"]))

    novel_path = resolve_path(cfg["paths"]["novel_chunks"])
    out_path = resolve_path(cfg["paths"]["ai_generated"])
    min_c = int(cfg["data"]["min_chars"])
    max_c = int(cfg["data"]["max_chars"])
    ai_cfg = cfg["data"]["ai_generation"]
    batch_size = int(ai_cfg["batch_size"])
    max_new_tokens = int(ai_cfg["max_new_tokens"])
    temperature = float(ai_cfg["temperature"])
    top_p = float(ai_cfg["top_p"])

    novel_records = read_jsonl(novel_path)
    # 构建原著 10-gram 索引，严格防原著句子抄袭泄漏进 AI 类
    novel_ngrams: set[str] = set()
    for r in novel_records:
        novel_ngrams.update(char_ngrams(r["text"], n=10))

    tasks = build_generation_tasks(novel_records, cfg)
    if limit is not None:
        tasks = tasks[:limit]

    # 断点续传：跳过已经成功生成的 task_id
    done_ids: set[str] = set()
    if out_path.exists():
        existing = read_jsonl(out_path)
        done_ids = {r["id"] for r in existing}
        print(f"♻️ 检测到断点缓存：{len(done_ids)} 条 AI 仿写已完成，将继续生成剩余任务。")

    pending = [t for t in tasks if t["task_id"] not in done_ids]
    if not pending:
        print(f"✅ 所有 {len(tasks)} 条 AI 仿写任务均已完成！文件路径：{out_path}")
        return out_path

    # 按生成器分组，避免频繁切换显存权重
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for t in pending:
        grouped[t["model_id"]].append(t)

    fallback_model_id = "01-ai/Yi-1.5-9B-Chat"
    total_saved = len(done_ids)

    for model_id, model_tasks in grouped.items():
        gen_name = model_tasks[0]["generator_name"]
        trust_rc = model_tasks[0]["trust_remote_code"]
        active_model_id = model_id
        try:
            tokenizer, model = _load_hf_generator(model_id, trust_remote_code=trust_rc)
        except Exception as exc:
            print(f"⚠️ 加载 {model_id} 失败（{exc}），自动切换至备用异源模型 {fallback_model_id} ...")
            active_model_id = fallback_model_id
            gen_name = "Yi-1.5-9B-Chat(fallback)"
            tokenizer, model = _load_hf_generator(fallback_model_id, trust_remote_code=False)

        remaining = list(model_tasks)
        for attempt in range(max_retries + 1):
            if not remaining:
                break
            next_retry: List[Dict[str, Any]] = []
            desc = f"[{gen_name}] 第 {attempt + 1} 轮生成"
            pbar = tqdm(range(0, len(remaining), batch_size), desc=desc)
            for start in pbar:
                batch = remaining[start : start + batch_size]
                prompts = [b["user_prompt"] for b in batch]
                raw_outputs = _batch_generate_texts(
                    tokenizer,
                    model,
                    prompts,
                    max_new_tokens=max_new_tokens,
                    temperature=min(1.0, temperature + 0.05 * attempt),
                    top_p=top_p,
                )

                accepted: List[Dict[str, Any]] = []
                for task_item, raw_out in zip(batch, raw_outputs):
                    cleaned = trim_to_length_window(raw_out, min_chars=min_c, max_chars=max_c)
                    if cleaned is None:
                        next_retry.append(task_item)
                        continue
                    dirty, _ = is_dirty_ai_sample(cleaned)
                    if dirty:
                        next_retry.append(task_item)
                        continue
                    overlap = max_overlap_ratio(cleaned, novel_ngrams, n=10)
                    if overlap > 0.12:
                        # 疑似抄袭原著原文，拒绝并重试
                        next_retry.append(task_item)
                        continue
                    accepted.append(
                        {
                            "id": task_item["task_id"],
                            "label": 2,
                            "chapter": task_item["chapter"],
                            "source_model": gen_name,
                            "hf_model_id": active_model_id,
                            "prompt_mode": task_item["prompt_mode"],
                            "char_len": len(cleaned),
                            "overlap_ratio": round(overlap, 4),
                            "text": cleaned,
                        }
                    )

                if accepted:
                    append_jsonl(accepted, out_path)
                    total_saved += len(accepted)
                pbar.set_postfix(saved=total_saved, retry=len(next_retry))

            remaining = next_retry

        # 彻底释放当前模型显存，为下一个模型腾出空间
        del model
        del tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"🎉 异源 AI 仿写生成结束！累计产出有效样本 {total_saved} 条 -> {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab A100 异源大模型批量仿写生成器")
    parser.add_argument("--config", type=str, default=None, help="配置文件路径")
    parser.add_argument("--limit", type=int, default=None, help="仅生成前 N 条（快速调试用）")
    args = parser.parse_args()
    run_ai_generation(config_path=args.config, limit=args.limit)


if __name__ == "__main__":
    main()
