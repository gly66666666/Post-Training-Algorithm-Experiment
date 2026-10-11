#!/usr/bin/env python
"""SFT 训练骨架（TRL 1.15 + LoRA，单卡）。

用法：
    # 冒烟（500 条玩具数据，10 分钟内跑完）
    python scripts/00_make_toy.py
    python scripts/01_sft.py --config configs/smoke_sft.yaml

    # 正式训练
    python scripts/01_sft.py --config configs/sft_base.yaml

    # 训练完直接合并成完整权重目录（做 DPO 之前必须合并）
    python scripts/01_sft.py --config configs/sft_base.yaml --merge

数据格式（jsonl，每行一个样本）：
    {"id": "...", "messages": [{"role":"user","content":"..."},
                               {"role":"assistant","content":"..."}]}

关键点：
- loss 只算 assistant token：conversational 格式下用 `assistant_only_loss=True`
- 训练前会做一次 mask 自检，把「被监督 token 占比」写进 out_dir/mask_report.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

from common import (
    build_lora_config,
    env_snapshot,
    filter_known_fields,
    from_pretrained_dtype_kwargs,
    load_yaml,
    resolve_warmup,
    set_seed as _set_seed,
)


def mask_sanity_check(tok, sample, out_dir: str) -> dict:
    """验证 loss 是否只落在 assistant token 上。

    返回被监督 token 占比，并落盘报告。正常应落在 0.3~0.6。
    """
    msgs = sample["messages"]
    report = {"ok": False, "ratio": None, "note": ""}
    try:
        enc = tok.apply_chat_template(
            msgs, tokenize=True, return_dict=True, return_assistant_tokens_mask=True
        )
        mask = enc.get("assistant_masks") or enc.get("assistant_tokens_mask")
        if mask is None:
            raise KeyError("no assistant mask returned")
        ids = enc["input_ids"]
        n_total, n_sup = len(ids), int(sum(mask))
        report.update(
            ok=0 < n_sup < n_total,
            ratio=round(n_sup / n_total, 4),
            n_total=n_total,
            n_supervised=n_sup,
            note="assistant_only_loss 语义下的监督 token 占比",
        )
        # 打印被监督部分的纯文本，肉眼确认起点正确
        sup_text = tok.decode([t for t, m in zip(ids, mask) if m])
        report["supervised_text_head"] = sup_text[:120]
    except Exception as e:  # 老版本没有 return_assistant_tokens_mask
        report["note"] = f"跳过自检（{type(e).__name__}: {e}）"
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(out_dir) / "mask_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="configs/*.yaml")
    ap.add_argument("--data", default=None, help="覆盖配置里的数据路径")
    ap.add_argument("--max_samples", type=int, default=None, help="只取前 N 条（冒烟用）")
    ap.add_argument("--out_dir", default=None, help="覆盖输出目录")
    ap.add_argument("--merge", action="store_true", help="训练后合并 LoRA 到完整权重目录")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    _set_seed(int(cfg.get("seed", 42)))

    out_dir = args.out_dir or cfg.get("out_dir", "outputs/sft-main")
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    env_snapshot(out_dir)

    model_path = cfg["model"]
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
        print(f"[info] pad_token 未设置，已用 eos_token 顶替：{tok.pad_token}")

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
    assert "messages" in rows[0], "SFT 数据必须是 conversational 格式（含 messages 字段）"

    rep = mask_sanity_check(tok, rows[0], out_dir)
    print(f"[check] mask 自检：{rep}")
    if rep.get("ratio") is not None and not (0.05 < rep["ratio"] < 0.95):
        print("[warn] 监督 token 占比异常，确认 assistant_only_loss 与模板是否正确")

    ds = Dataset.from_list(rows)
    print(f"[data] {len(ds)} 条样本")

    # ---------- 模型 ----------
    dtype_kwargs = from_pretrained_dtype_kwargs(AutoModelForCausalLM, cfg.get("dtype", "bfloat16"))
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        attn_implementation=cfg.get("attn_implementation", "sdpa"),
        **dtype_kwargs,
    )
    model.config.use_cache = False  # 训练时必须关 KV cache

    peft_cfg = build_lora_config(cfg.get("peft"))

    # ---------- 训练参数 ----------
    sft_sec = dict(cfg.get("sft", {}))
    train_sec = dict(cfg.get("train", {}))
    merged_sec = {**sft_sec, **train_sec}
    cfg_kwargs = filter_known_fields(SFTConfig, merged_sec, where=f"{args.config}:sft+train")
    cfg_kwargs = resolve_warmup(SFTConfig, cfg_kwargs, n_samples=len(ds))
    sft_args = SFTConfig(output_dir=out_dir, **cfg_kwargs)

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=ds,
        peft_config=peft_cfg,
        processing_class=tok,
    )

    trainer.train()

    adapter_dir = str(Path(out_dir) / "adapter")
    trainer.save_model(adapter_dir)
    print(f"[save] LoRA adapter -> {adapter_dir}")

    if args.merge:
        merged_dir = str(Path(out_dir) / "merged")
        if peft_cfg is None:
            trainer.model.save_pretrained(merged_dir)
        else:
            merged = trainer.model.merge_and_unload()  # 注意：这会销毁训练时的 peft 包装
            merged.save_pretrained(merged_dir)
        tok.save_pretrained(merged_dir)
        print(f"[save] 合并权重 -> {merged_dir}  （下一步 DPO 请把 config 的 model 指向这里）")

    with open(Path(out_dir) / "run_config.json", "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "config": cfg}, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
