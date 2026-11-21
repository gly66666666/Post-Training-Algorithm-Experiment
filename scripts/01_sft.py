#!/usr/bin/env python
"""Single-GPU LoRA SFT with strict chat masks and complete-checkpoint resumption."""
from datasets import Dataset
from transformers import AutoModelForCausalLM
from trl import SFTConfig, SFTTrainer

from chat_contract import check_actual_sft_batch, configure_tokenizer
from common import build_lora_config, env_snapshot, from_pretrained_dtype_kwargs
from training_runtime import runtime_callback, write_json
from training_setup import arguments, prepare
from memory_runtime import activation_memory


def main():
    args = arguments(__doc__)
    cfg, rows, validation, tok, effective, output, manifest, resume = prepare(args, "sft", SFTConfig)
    if args.validate_only:
        print("[validated] SFT inputs/checkpoint; no model weights loaded")
        return
    env_snapshot(str(output))
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model"], revision=cfg.get("model_revision"),
        attn_implementation=cfg.get("attn_implementation", "sdpa"),
        **from_pretrained_dtype_kwargs(AutoModelForCausalLM, cfg.get("dtype", "bfloat16")))
    configure_tokenizer(tok, model)
    model.config.use_cache = False
    to_dataset = lambda data: Dataset.from_list([{"messages": r["messages"]} for r in data])
    trainer = SFTTrainer(model=model, args=SFTConfig(output_dir=str(output), **effective),
                         train_dataset=to_dataset(rows), eval_dataset=to_dataset(validation) if validation else None,
                         peft_config=build_lora_config(cfg.get("peft")), processing_class=tok,
                         callbacks=[runtime_callback(manifest, args.stop_after_steps)])
    report = check_actual_sft_batch(trainer, effective.get("assistant_only_loss", False), rows, validation)
    write_json(output / "actual_batch_report.json", report)
    with activation_memory(output):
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
        merged = trainer.model.merge_and_unload() if cfg.get("peft") else trainer.model
        merged.config.use_cache = True
        merged.save_pretrained(output / "merged")
        tok.save_pretrained(output / "merged")
    print(f"[saved] {output}; global_step={trainer.state.global_step}")


if __name__ == "__main__":
    main()
