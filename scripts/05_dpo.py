#!/usr/bin/env python
"""DPO 训练骨架（TRL 1.15 + LoRA，单卡）。

用法：
    # 冒烟（玩具偏好数据）
    python scripts/00_make_toy.py
    python scripts/05_dpo.py --config configs/smoke_dpo.yaml

    # 正式训练（model 必须指向【合并后的 π_SFT】权重目录）
    python scripts/05_dpo.py --config configs/dpo_beta010.yaml
    python scripts/05_dpo.py --config configs/dpo_beta010.yaml --merge

数据格式（jsonl，每行一个偏好对，纯文本）：
    {"prompt": "...", "chosen": "...", "rejected": "...", "delta_score": 2, ...}

⚠️ 两个最容易踩的坑，脚本里都做了检查：
1. reference 必须是 π_SFT。本脚本用 ref_model=None（= 训练起点的策略快照），
   配合「在 π_SFT 之上新建 LoRA adapter」，关闭 adapter 得到的就是 π_SFT。
   如果 model 指向的是预训练 Base 权重，脚本会直接报错退出。
2. DPO 的学习率要比 SFT 小 1~2 个数量级（LoRA：5e-6 ~ 2e-5）。lr >= 1e-4 会告警。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer

from common import (
    build_lora_config,
    env_snapshot,
    filter_known_fields,
    from_pretrained_dtype_kwargs,
    load_yaml,
    resolve_warmup,
    set_seed,
)


def guard_reference(model_path: str) -> None:
    """提醒：DPO 的起点必须是 π_SFT，不能是预训练 Base。"""
    low = str(model_path).lower()
    suspicious = any(k in low for k in ["base", "pretrain", "qwen2.5-1.5b", "qwen2.5-0.5b"])
    has_sft_marker = any(k in low for k in ["sft", "merged", "outputs"])
    if suspicious and not has_sft_marker:
        print(
            "\n[FATAL] model 看起来是预训练基座，而不是合并后的 π_SFT。\n"
            "        DPO 的 reference 必须是 π_SFT：请先跑\n"
            "          python scripts/01_sft.py --config configs/sft_base.yaml --merge\n"
            "        然后把 configs/dpo_*.yaml 里的 model 指向 outputs/sft-main/merged\n"
        )
        raise SystemExit(1)


def guard_lr(lr: float) -> None:
    if lr >= 1e-4:
        print(
            f"\n[warn] DPO learning_rate={lr} 偏高。LoRA-DPO 常用 5e-6~2e-5，\n"
            "       SFT 的 1e-4 直接用在 DPO 上几乎必然把模型训坏。\n"
            "       如果你是特意在做 EXP-lr-2（预期失败的消融），请忽略本告警。\n"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", default=None)
    ap.add_argument("--max_samples", type=int, default=None)
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    set_seed(int(cfg.get("seed", 42)))

    out_dir = args.out_dir or cfg.get("out_dir", "outputs/dpo-main")
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    env_snapshot(out_dir)

    model_path = cfg["model"]
    guard_reference(model_path)

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if tok.padding_side != "left":
        # DPOTrainer 文档要求 padding side = left
        tok.padding_side = "left"

    # ---------- 数据 ----------
    data_path = args.data or cfg["data"]
    rows = []
    with open(data_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if args.max_samples:
        rows = rows[: args.max_samples]
    if cfg.get("max_samples"):
        rows = rows[: int(cfg["max_samples"])]
    if not rows:
        raise SystemExit(f"数据为空：{data_path}")
    need = {"prompt", "chosen", "rejected"}
    assert need.issubset(rows[0].keys()), f"偏好数据缺少字段：{need - set(rows[0].keys())}"

    # 只保留 DPOTrainer 需要的列，多余列会被当成 dataset 特征，可能引起不必要的警告
    ds = Dataset.from_list([{k: r[k] for k in ("prompt", "chosen", "rejected")} for r in rows])

    # 长度偏置的体检：这个数字放进 README，几乎必然是"坏消息"
    import statistics as st

    lc = [len(r["chosen"]) for r in rows]
    lr_ = [len(r["rejected"]) for r in rows]
    p_longer = sum(a > b for a, b in zip(lc, lr_)) / len(rows)
    stat = {
        "n_pairs": len(rows),
        "chosen_len_mean": round(st.mean(lc), 1),
        "rejected_len_mean": round(st.mean(lr_), 1),
        "P(chosen 更长)": round(p_longer, 3),
    }
    print(f"[data] 偏好数据统计：{stat}")
    if p_longer > 0.8:
        print(
            "[warn] 超过 80% 的 pair 里 chosen 更长 —— 存在严重长度偏置，\n"
            "       DPO 很可能只学到「写长一点」。建议做长度分层匹配或换 sigmoid_norm。"
        )
    with open(Path(out_dir) / "pref_stats.json", "w", encoding="utf-8") as f:
        json.dump(stat, f, ensure_ascii=False, indent=2)

    # ---------- 模型 ----------
    dtype_kwargs = from_pretrained_dtype_kwargs(AutoModelForCausalLM, cfg.get("dtype", "bfloat16"))
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        attn_implementation=cfg.get("attn_implementation", "sdpa"),
        **dtype_kwargs,
    )
    model.config.use_cache = False

    peft_cfg = build_lora_config(cfg.get("peft"))

    # ---------- 训练参数 ----------
    dpo_sec = dict(cfg.get("dpo", {}))
    train_sec = dict(cfg.get("train", {}))
    merged = {**dpo_sec, **train_sec}
    guard_lr(float(merged.get("learning_rate", 5e-6)))
    cfg_kwargs = filter_known_fields(DPOConfig, merged, where=f"{args.config}:dpo+train")
    cfg_kwargs = resolve_warmup(DPOConfig, cfg_kwargs, n_samples=len(ds))

    args_obj = DPOConfig(output_dir=out_dir, **cfg_kwargs)

    # 密集存 ckpt：LoRA adapter 只有几十 MB，没有理由不存
    save_frac = cfg.get("save_frac", 0.25)
    if save_frac:
        bs = int(merged.get("per_device_train_batch_size", 4))
        ga = int(merged.get("gradient_accumulation_steps", 8))
        epochs = float(merged.get("num_train_epochs", 1))
        steps_per_epoch = max(1, math.ceil(len(ds) / (bs * ga)))
        args_obj.save_strategy = "steps"
        args_obj.save_steps = max(1, int(steps_per_epoch * epochs * save_frac))
        args_obj.save_total_limit = cfg.get("save_total_limit", 20)
        print(f"[ckpt] 每 {args_obj.save_steps} 步存一个 adapter（0.25 epoch 粒度）")

    trainer = DPOTrainer(
        model=model,
        ref_model=None,  # None -> 用训练起点策略快照；配合 LoRA 等价于 π_SFT
        args=args_obj,
        train_dataset=ds,
        peft_config=peft_cfg,
        processing_class=tok,
    )

    print("[train] 开始 DPO 训练，请盯住这四条曲线：")
    print("        rewards/accuracies（几百步冲到 >0.95 就是过拟合）")
    print("        rewards/margins    （暴涨但下游变差 = 过度优化）")
    print("        logps/chosen       （明显下降 = 危险，需要 RPO）")
    print("        logps/rejected     （应明显下降）")

    trainer.train()

    adapter_dir = str(Path(out_dir) / "adapter")
    trainer.save_model(adapter_dir)
    print(f"[save] LoRA adapter -> {adapter_dir}")

    if args.merge:
        merged_dir = str(Path(out_dir) / "merged")
        if peft_cfg is None:
            trainer.model.save_pretrained(merged_dir)
        else:
            trainer.model.merge_and_unload().save_pretrained(merged_dir)
        tok.save_pretrained(merged_dir)
        print(f"[save] 合并权重 -> {merged_dir}")

    with open(Path(out_dir) / "run_config.json", "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "config": cfg}, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
