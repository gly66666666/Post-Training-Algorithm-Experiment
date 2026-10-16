"""Shared setup; validates every row and fingerprints the active run before training."""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

from chat_contract import configure_tokenizer, validate_tokenized_rows
from common import filter_known_fields, load_yaml, resolve_warmup, set_seed
from data_contracts import as_preference, digest, read_jsonl, require
from training_runtime import build_manifest, model_files_fingerprint, resolve_resume, write_json


def arguments(description):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--config", required=True)
    ap.add_argument("--data")
    ap.add_argument("--eval_data")
    ap.add_argument("--out_dir")
    ap.add_argument("--max_samples", type=int)
    ap.add_argument("--max_steps", type=int)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--validate_only", action="store_true",
                    help="Validate active data/template/config and any requested checkpoint, without loading model weights")
    ap.add_argument("--resume_from_checkpoint", nargs="?", const="latest",
                    help="Explicit complete checkpoint directory, or latest in output directory")
    ap.add_argument("--stop_after_steps", type=int,
                    help="Save a full checkpoint and stop at this absolute optimizer step (for recovery validation)")
    return ap.parse_args()


def prepare(args, stage, config_cls, model_guard=None):
    from transformers import AutoConfig, AutoTokenizer

    require(int(os.environ.get("WORLD_SIZE", "1")) == 1, "Only single-process training is supported")
    cfg = load_yaml(args.config)
    if stage == "dpo":
        from dpo_compat import validate_dpo_loss
        validate_dpo_loss(cfg.get("dpo", {}))
    if model_guard is not None:
        model_guard(cfg["model"])
    if stage == "dpo":
        require(bool(cfg.get("peft")), "DPO requires a new LoRA on merged SFT weights")
        require(not (Path(cfg["model"]) / "adapter_config.json").exists(), "DPO starting weights must be merged SFT, not an adapter directory")
    if not Path(cfg["model"]).is_dir():
        model_config = AutoConfig.from_pretrained(cfg["model"], revision=cfg.get("model_revision"), trust_remote_code=False)
        resolved_revision = getattr(model_config, "_commit_hash", None)
        require(bool(resolved_revision), "Cannot resolve remote model commit; set model_revision")
        cfg["model_revision"] = resolved_revision
    set_seed(int(cfg.get("seed", 42)))
    kind = "sft" if stage == "sft" else "preference"
    rows = read_jsonl(args.data or cfg["data"], kind)
    for limit in (args.max_samples, cfg.get("max_samples")):
        if limit is not None:
            require(int(limit) > 0, "max_samples must be positive")
            rows = rows[:int(limit)]
    eval_path = args.eval_data or cfg.get("eval_data")
    validation = read_jsonl(eval_path, kind) if eval_path else None
    if validation:
        def key(row):
            return row.get("group_id") or digest(row.get("prompt", row.get("messages", [])[:-1]))
        require(not ({key(r) for r in rows} & {key(r) for r in validation}), "Training/validation overlap")
    if stage == "dpo":
        rows = [as_preference(r) for r in rows]
        validation = [as_preference(r) for r in validation] if validation else None
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"], revision=cfg.get("model_revision"), trust_remote_code=False)
    template = configure_tokenizer(tokenizer)
    tokenizer.padding_side = "right" if stage == "sft" else "left"
    effective = {**cfg.get(stage, {}), **cfg.get("train", {})}
    effective["seed"] = int(cfg.get("seed", 42))
    effective["data_seed"] = int(cfg.get("seed", 42))
    effective["save_only_model"] = False
    if args.max_steps is not None:
        require(args.max_steps > 0, "max_steps must be positive")
        effective["max_steps"] = args.max_steps
    if args.stop_after_steps is not None:
        require(args.stop_after_steps > 0, "stop_after_steps must be positive")
    if stage == "sft":
        effective["eos_token"] = "<|im_end|>"
    elif "max_prompt_length" in config_cls.__dataclass_fields__:
        # Older TRL defaults to 512, which silently clips some real Chinese prompts.
        # Whole-sequence validation below remains the actual length limit.
        effective.setdefault("max_prompt_length", None)
    effective = resolve_warmup(config_cls, filter_known_fields(config_cls, effective, args.config), len(rows))
    if stage == "dpo" and cfg.get("save_frac"):
        fraction = float(cfg["save_frac"])
        require(0 < fraction <= 1, "save_frac must be within (0, 1]")
        steps = int(effective.get("max_steps", -1))
        if steps <= 0:
            steps = math.ceil(len(rows) / (effective.get("per_device_train_batch_size", 4) * effective.get("gradient_accumulation_steps", 1)))
            steps = math.ceil(steps * float(effective.get("num_train_epochs", 1)))
        effective.update(save_strategy="steps", save_steps=max(1, int(steps * fraction)),
                         save_total_limit=int(cfg.get("save_total_limit", 4)))
    if not validation:
        require(effective.get("eval_strategy", "no") == "no", "eval_strategy requires eval_data")
    reports = {"train": validate_tokenized_rows(tokenizer, rows, kind, int(effective.get("max_length", 1024)),
                                               effective.get("assistant_only_loss", True))}
    if validation:
        reports["validation"] = validate_tokenized_rows(tokenizer, validation, kind, int(effective.get("max_length", 1024)),
                                                        effective.get("assistant_only_loss", True))
    manifest = build_manifest(stage, cfg, rows, template, effective)
    manifest["tokenization_contract"] = "explicit_qwen_no_truncation_v2"
    manifest["validation_sha256"] = digest(validation) if validation else None
    manifest["model_dtype"] = cfg.get("dtype", "bfloat16")
    manifest["attention"] = cfg.get("attn_implementation", "sdpa")
    manifest["model_files"] = model_files_fingerprint(cfg["model"])
    output = Path(args.out_dir or cfg.get("out_dir", f"outputs/{stage}-main"))
    resume = resolve_resume(args.resume_from_checkpoint, output, manifest)
    if not args.validate_only:
        write_json(output / "run_manifest.json", manifest)
        write_json(output / ("mask_report.json" if stage == "sft" else "token_report.json"), reports)
        write_json(output / "run_config.json", {"args": vars(args), "config": cfg, "effective_training": effective,
                                               "resume_checkpoint": resume})
    print(f"[data] train={len(rows)}, validation={len(validation or [])}, token checks={reports}")
    print(f"[resume] {resume or 'new run'}")
    return cfg, rows, validation, tokenizer, effective, output, manifest, resume
