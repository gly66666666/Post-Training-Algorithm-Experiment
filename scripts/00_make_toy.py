#!/usr/bin/env python
"""生成玩具数据，用来在下载真实数据集之前先把流水线跑通（冒烟测试）。

    python scripts/00_make_toy.py

产出：
    data/toy_sft.jsonl     —— conversational 格式（messages），给 01_sft.py
    data/toy_pref.jsonl    —— 纯文本格式（prompt/chosen/rejected），给 05_dpo.py
"""
from __future__ import annotations

import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

TASKS = [
    "用三句话介绍{}。",
    "解释{}的核心思想，要求不超过 80 字。",
    "把下面这句话改写成更正式的表达：{}。",
    "列出{}的优缺点，用 JSON 输出。",
    "写一个 Python 函数，实现{}。",
]
TOPICS = ["梯度下降", "注意力机制", "LoRA", "DPO", "KL 散度", "拒绝采样", "偏好学习", "指令微调"]
GOOD_TMPL = "{}：先给出定义，再说明它在实践中的作用，最后给一句使用建议。要点清楚、不冗余。"
BAD_TMPL = "嗯，这个问题嘛，我觉得{}大概就是这样吧，可能还有一些别的东西，反正我也不太确定，就先这样。"


def build_sft(n: int, seed: int):
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        task = rng.choice(TASKS).format(rng.choice(TOPICS))
        rows.append(
            {
                "id": f"toy-sft-{i:05d}",
                "source": "toy",
                "messages": [
                    {"role": "user", "content": task},
                    {"role": "assistant", "content": GOOD_TMPL.format(rng.choice(TOPICS))},
                ],
            }
        )
    return rows


def build_pref(n: int, seed: int):
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        task = rng.choice(TASKS).format(rng.choice(TOPICS))
        topic = rng.choice(TOPICS)
        rows.append(
            {
                "id": f"toy-pref-{i:05d}",
                "prompt": task,
                "chosen": GOOD_TMPL.format(topic),
                "rejected": BAD_TMPL.format(topic),
                "delta_score": 3,
                "channel": "synthetic",
                "category": "toy",
            }
        )
    return rows


def main():
    sft = build_sft(500, seed=42)
    pref = build_pref(200, seed=42)
    out_sft = ROOT / "data" / "toy_sft.jsonl"
    out_pref = ROOT / "data" / "toy_pref.jsonl"

    out_sft.parent.mkdir(parents=True, exist_ok=True)
    with open(out_sft, "w", encoding="utf-8") as f:
        for r in sft:
            f.write(_dump(r))
    with open(out_pref, "w", encoding="utf-8") as f:
        for r in pref:
            f.write(_dump(r))
    print(f"写入 {out_sft} ({len(sft)} 条) 和 {out_pref} ({len(pref)} 条)")
    print("接下来：")
    print("  python scripts/01_sft.py --config configs/smoke_sft.yaml")
    print("  python scripts/05_dpo.py --config configs/smoke_dpo.yaml")


def _dump(row) -> str:
    import json

    return json.dumps(row, ensure_ascii=False) + "\n"


if __name__ == "__main__":
    main()
