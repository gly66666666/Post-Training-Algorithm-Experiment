#!/usr/bin/env python
"""Single-GPU LoRA DPO using a merged SFT reference and conversational data."""
from collections import Counter
import statistics

from datasets import Dataset
from transformers import AutoModelForCausalLM
from trl import DPOConfig

from chat_contract import configure_tokenizer
from common import build_lora_config, env_snapshot, from_pretrained_dtype_kwargs
from data_contracts import require
from dpo_compat import ContractDPOTrainer, check_prepared_dpo
from training_runtime import runtime_callback, write_json
from training_setup import arguments, prepare


def guard_reference(model_path):
    low = str(model_path).lower()
    suspicious = any(k in low for k in ("base", "pretrain", "qwen2.5-1.5b", "qwen2.5-0.5b"))
    require(not suspicious or any(k in low for k in ("sft", "merged", "outputs")),
            "DPO requires the merged SFT starting model, not Base")


def main():
    args = arguments(__doc__)
    cfg, rows, validation, tok, effective, output, manifest, resume = prepare(args, "dpo", DPOConfig, guard_reference)
    if args.validate_only:
        print("[validated] DPO inputs/checkpoint; no model weights loaded")
        return
    env_snapshot(str(output))
    if float(effective.get("learning_rate", 5e-6)) >= 1e-4:
        print("[warn] High DPO learning rate: monitor validation and generation, not loss alone")
    chosen = [r["chosen"][0]["content"] for r in rows]
    rejected = [r["rejected"][0]["content"] for r in rows]
    stats = {"n_pairs": len(rows), "labels": dict(Counter(r.get("label_origin", "unspecified") for r in rows))}
    for unit, lengths in (("characters", lambda text: len(text)),
                          ("tokens", lambda text: len(tok(text, add_special_tokens=False)["input_ids"]))):
        lc, lr = list(map(lengths, chosen)), list(map(lengths, rejected))
        stats[unit] = {"chosen_mean": statistics.mean(lc), "rejected_mean": statistics.mean(lr),
                       "p_chosen_longer": sum(c > r for c, r in zip(lc, lr)) / len(rows)}
    write_json(output / "pref_stats.json", stats)
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model"], revision=cfg.get("model_revision"),
        attn_implementation=cfg.get("attn_implementation", "sdpa"),
        **from_pretrained_dtype_kwargs(AutoModelForCausalLM, cfg.get("dtype", "bfloat16")))
    configure_tokenizer(tok, model)
    model.config.use_cache = False
    dpo_args = DPOConfig(output_dir=str(output), **effective)
    to_dataset = lambda data: Dataset.from_list([{k: r[k] for k in ("prompt", "chosen", "rejected")} for r in data])
    trainer = ContractDPOTrainer(model=model, ref_model=None, args=dpo_args, train_dataset=to_dataset(rows),
                         eval_dataset=to_dataset(validation) if validation else None,
                         peft_config=build_lora_config(cfg["peft"]), processing_class=tok,
                         callbacks=[runtime_callback(manifest, args.stop_after_steps)])
    write_json(output / "actual_dpo_tokens.json", check_prepared_dpo(
        trainer, tok, rows, validation, int(effective.get("max_length", 1024))))
    result = trainer.train(resume_from_checkpoint=resume)
    trainer.save_state()
    write_json(output / "train_metrics.json", result.metrics)
    write_json(output / "trainer_log_history.json", trainer.state.log_history)
    if args.stop_after_steps and trainer.state.global_step < trainer.state.max_steps:
        print(f"[stopped] step={trainer.state.global_step}; resume from checkpoint to finish")
        return
    trainer.save_model(str(output / "adapter"))
    tok.save_pretrained(output / "adapter")
    if args.merge:
        merged = trainer.model.merge_and_unload()
        merged.config.use_cache = True
        merged.save_pretrained(output / "merged")
        tok.save_pretrained(output / "merged")
    print(f"[saved] {output}; global_step={trainer.state.global_step}")


if __name__ == "__main__":
    main()
