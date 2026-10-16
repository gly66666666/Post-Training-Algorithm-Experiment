"""Verify real Chinese data with actual Trainer preprocessing, without model weights or GPU.

Creates only a tiny random Qwen model with the real tokenizer's vocabulary.
This is a tokenization/masking check, not a model quality experiment.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from chat_contract import configure_tokenizer, validate_tokenized_rows, check_actual_sft_batch
from data_contracts import read_jsonl, as_preference, require
from training_runtime import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--revision")
    parser.add_argument("--report", default="outputs/trainer-preparation.json")
    args = parser.parse_args()
    from dpo_compat import ContractDPOTrainer, check_prepared_dpo
    from datasets import Dataset
    from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM
    from trl import SFTConfig, SFTTrainer, DPOConfig
    from peft import LoraConfig

    tok = AutoTokenizer.from_pretrained(args.tokenizer, revision=args.revision, trust_remote_code=False)
    configure_tokenizer(tok)
    report, sources = {}, {}
    for file in sorted((ROOT / "data" / "mini_zh").glob("*.jsonl")):
        kind = "preference" if file.stem.startswith("pref") else "sft" if file.stem.startswith("sft") else "eval"
        rows = read_jsonl(file, kind)
        if kind == "preference":
            rows = [as_preference(row) for row in rows]
        sources[file.stem] = rows
        report[file.stem] = validate_tokenized_rows(tok, rows, kind, 1536)

    def model():
        result = Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tok), hidden_size=16, intermediate_size=32,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
            max_position_embeddings=2048, tie_word_embeddings=True))
        configure_tokenizer(tok, result)
        return result

    common = dict(bf16=False, fp16=False, use_cpu=True, report_to=[], disable_tqdm=True,
                  gradient_checkpointing=False, per_device_train_batch_size=1, max_steps=1)
    work = Path(args.report).with_suffix("")
    tok.padding_side = "right"
    sft = SFTTrainer(model=model(), processing_class=tok,
        args=SFTConfig(output_dir=str(work / "sft"), max_length=1536, assistant_only_loss=True,
            packing=False, dataset_num_proc=None, **common),
        train_dataset=Dataset.from_list([{"messages": r["messages"]} for r in sources["sft_train"]]))
    report["sft_actual_batch"] = check_actual_sft_batch(sft, True)
    require(len(sft.train_dataset) == len(sources["sft_train"]), "SFT preparation dropped rows")
    for prepared, row in zip(sft.train_dataset, sources["sft_train"]):
        expected = tok.apply_chat_template(row["messages"], tokenize=True, return_dict=True,
                                           return_assistant_tokens_mask=True)
        require(prepared["input_ids"] == expected["input_ids"], "SFT prepared tokens differ from the template")
        require(prepared["assistant_masks"] == expected["assistant_masks"], "SFT assistant masks differ")
    report["sft_all_prepared_rows"] = {"ok": True, "checked_rows": len(sources["sft_train"])}
    tok.padding_side = "left"
    limits = {"max_prompt_length": None} if "max_prompt_length" in DPOConfig.__dataclass_fields__ else {}
    dpo = ContractDPOTrainer(model=model(), processing_class=tok,
        args=DPOConfig(output_dir=str(work / "dpo"), max_length=1536,
            precompute_ref_log_probs=True, **limits, **common),
        train_dataset=Dataset.from_list(sources["pref_train"]),
        eval_dataset=Dataset.from_list(sources["pref_validation"]),
        peft_config=LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
    report["dpo_actual_tokens"] = check_prepared_dpo(dpo, tok, sources["pref_train"], sources["pref_validation"], 1536)
    require(report["dpo_actual_tokens"]["train"]["max_prompt_tokens"] > 512,
            "This fixture must include a prompt longer than the legacy TRL default")
    report["scope"] = "All six real Chinese datasets/tokenizer, actual SFT collator and DPO preparation; tiny random model, no training or GPU"
    report["tokenizer"] = {"source": args.tokenizer, "revision": args.revision}
    write_json(args.report, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
