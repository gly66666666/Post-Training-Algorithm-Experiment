"""Optional real-Trainer recovery test using a tiny RANDOM local Qwen model.

Needs requirements.train.txt, or requirements.train.cu124.txt with --direct.
No downloaded weights, GPU or benchmark scores.
Runs both actual CLI entries: continuous 4 steps versus stop at 2 + resume to 4.
"""
import json
import argparse
from importlib.metadata import version
import os
from pathlib import Path
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from data_contracts import write_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direct", action="store_true",
                        help="Run production entries directly (for the CUDA 12.4 dependency profile on CPU)")
    options = parser.parse_args()
    import torch
    import yaml
    from safetensors.torch import load_file
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    work = ROOT / "outputs" / ("cpu-integration-" + uuid.uuid4().hex[:8])
    work.mkdir(parents=True)
    vocab = {"<unk>": 0, "<|im_start|>": 1, "<|im_end|>": 2, "<|endoftext|>": 3}
    vocab.update({symbol: i + 4 for i, symbol in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))})
    backend = Tokenizer(models.BPE(vocab, merges=[], unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>",
        eos_token="<|im_end|>", pad_token="<|endoftext|>",
        additional_special_tokens=["<|im_start|>", "<|im_end|>", "<|endoftext|>"])
    torch.manual_seed(42)
    base = work / "base"
    tokenizer.save_pretrained(base)
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=512,
        eos_token_id=2, pad_token_id=3, tie_word_embeddings=True))
    model.save_pretrained(base)
    sft = [{"id": str(i), "messages": [{"role": "user", "content": f"甲 {i}"},
             {"role": "assistant", "content": "乙 丙"}]} for i in range(4)]
    pref = [{"id": str(i), "prompt": f"甲 {i}", "chosen": "乙 丙", "rejected": "丁 丙"} for i in range(4)]
    write_jsonl(sft, work / "sft.jsonl")
    write_jsonl(pref, work / "pref.jsonl")
    common = {"seed": 42, "dtype": "float32", "attn_implementation": "sdpa",
              "peft": {"r": 2, "lora_alpha": 4, "lora_dropout": 0.0, "target_modules": ["q_proj", "v_proj"]},
              "train": {"use_cpu": True, "bf16": False, "fp16": False, "max_steps": 4,
                        "per_device_train_batch_size": 1, "gradient_accumulation_steps": 1,
                        "learning_rate": 1e-3, "warmup_ratio": 0.0, "logging_steps": 1,
                        "save_strategy": "steps", "save_steps": 2, "save_total_limit": 4,
                        "gradient_checkpointing": False, "dataloader_num_workers": 0,
                        "report_to": [], "disable_tqdm": True}}
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false")
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    def run(stage, cfg, output, extra=()):
        path = work / (stage + ".yaml")
        path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
        log = work / f"{stage}-{output.name}-{'resume' if extra else 'initial'}.log"
        with log.open("w", encoding="utf-8") as handle:
            entry = str(ROOT / "scripts" / ("01_sft.py" if stage == "sft" else "05_dpo.py"))
            prefix = [sys.executable, "-X", "utf8"]
            if not options.direct:
                prefix.append(str(ROOT / "tests" / "cpu_entry.py"))
            process = subprocess.run([*prefix, entry,
                "--config", str(path), "--out_dir", str(output), "--merge", *extra], cwd=ROOT, env=env,
                stdout=handle, stderr=subprocess.STDOUT, timeout=180, creationflags=flags)
        if process.returncode:
            raise RuntimeError(log.read_text(encoding="utf-8"))
    results = {}
    for stage in ("sft", "dpo"):
        cfg = {**common, "model": str(base if stage == "sft" else work / "sft-full" / "merged"),
               "data": str(work / ("sft.jsonl" if stage == "sft" else "pref.jsonl"))}
        cfg[stage] = {"max_length": 256, "packing": False, "assistant_only_loss": True, "dataset_num_proc": None} if stage == "sft" else {
            "max_length": 256, "beta": 0.1, "loss_type": ["sigmoid"], "loss_weights": [1.0], "precompute_ref_log_probs": True}
        full, resumed = work / (stage + "-full"), work / (stage + "-resumed")
        run(stage, cfg, full)
        run(stage, cfg, resumed, ["--stop_after_steps", "2"])
        assert (resumed / "checkpoint-2" / "optimizer.pt").exists()
        run(stage, cfg, resumed, ["--resume_from_checkpoint", "latest"])
        state = json.loads((resumed / "trainer_state.json").read_text(encoding="utf-8"))
        assert state["global_step"] == 4
        a, b = load_file(str(full / "adapter" / "adapter_model.safetensors")), load_file(str(resumed / "adapter" / "adapter_model.safetensors"))
        maximum = max(float((a[k] - b[k]).abs().max()) for k in a)
        assert maximum < 1e-6, (stage, maximum)
        results[stage] = {"final_step": 4, "max_parameter_difference": maximum}
    (work / "verification.json").write_text(json.dumps({"scope": "tiny_random_cpu_model_only",
        "backend": ("production Trainer on CPU; no LM-head replacement; not GPU validation" if options.direct else
                    "test-only differentiable torch LM-head when Triton is unavailable; not GPU fused-kernel validation"),
        "versions": {name: version(name)
                     for name in ("torch", "transformers", "trl", "peft", "datasets", "accelerate")},
        "results": results}, indent=2), encoding="utf-8")
    print(json.dumps({"work_dir": str(work), "results": results}, indent=2))


if __name__ == "__main__":
    main()
