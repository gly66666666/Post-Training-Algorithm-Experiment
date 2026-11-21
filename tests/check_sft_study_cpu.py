"""End-to-end CPU fixture for the SFT study release; uses a fake OSS transport."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from unittest.mock import patch


def run(root, work):
    import torch
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    sys.path[:0] = [str(root / "scripts"), str(root)]
    from chat_contract import configure_tokenizer
    from data_contracts import digest, write_jsonl
    from run_sft_study import Delivery, latest_checkpoint
    from sft_lora_study import TARGETS, intervene, load_model, measure, scorer, small_svd
    from training_runtime import write_json
    import receive_sft_study

    os.environ.update(OMP_NUM_THREADS="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_DATASETS_OFFLINE="1", PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    torch.set_num_threads(1)
    torch.manual_seed(42)
    base = work / "base"
    vocab = {"<unk>": 0, "<|im_start|>": 1, "<|im_end|>": 2, "<|endoftext|>": 3}
    vocab.update({token: 4 + i for i, token in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))})
    backend = Tokenizer(models.BPE(vocab, merges=[], unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>", eos_token="<|im_end|>",
        pad_token="<|endoftext|>", additional_special_tokens=["<|im_start|>", "<|im_end|>", "<|endoftext|>"])
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tok), hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=1024,
        tie_word_embeddings=True))
    configure_tokenizer(tok, model)
    model.save_pretrained(base)
    tok.save_pretrained(base)
    train, validation, study, adapter, merged = (work / name for name in ("train", "eval.jsonl", "study", "adapter", "merged"))
    examples = [{"id": str(i), "group_id": str(i), "prompt_hash": digest(i),
                 "messages": [{"role": "user", "content": f"Material {i}. Who? Short answer."}], "answers": ["yes"]}
                for i in range(12)]
    write_jsonl(examples, validation)
    data = work / "sft.jsonl"
    write_jsonl([{"id": str(i), "messages": row["messages"] + [{"role": "assistant", "content": "yes"}]}
                 for i, row in enumerate(examples)], data)
    config = work / "config.json"
    write_json(config, {"seed": 42, "model": str(base), "data": str(data), "dtype": "float32",
        "peft": {"r": 2, "lora_alpha": 4, "lora_dropout": 0.0, "target_modules": sorted(TARGETS), "trainable_token_indices": [2]},
        "sft": {"max_length": 512, "packing": False, "assistant_only_loss": True},
        "train": {"use_cpu": True, "per_device_train_batch_size": 1, "gradient_accumulation_steps": 2, "bf16": False,
            "learning_rate": 0.01, "save_strategy": "steps", "save_steps": 2, "logging_steps": 1,
            "report_to": [], "disable_tqdm": True}})

    def execute(*args):
        child = subprocess.run([sys.executable, "-B", *map(str, args)], cwd=root, capture_output=True,
                               text=True, encoding="utf-8", errors="replace", timeout=180)
        if child.returncode:
            raise RuntimeError(child.stdout + "\n" + child.stderr)

    cmd = ["scripts/01_sft.py", "--config", config, "--out_dir", train, "--max_steps", "4"]
    execute(*cmd, "--stop_after_steps", "2")
    checkpoint, step = latest_checkpoint(train, 4)
    assert step == 2
    execute(*cmd, "--resume_from_checkpoint", checkpoint)
    checkpoint, step = latest_checkpoint(train, 4)
    assert step == 4
    shutil.copytree(train / "adapter", adapter)
    execute("scripts/sft_export.py", "adapter", base, adapter, merged, "--device", "cpu")
    execute("scripts/sft_export.py", "merged", base, adapter, merged, "--device", "cpu")

    history = work / "history.json"
    write_json(history, {"cases": [{"id": "0"}]})
    flags = ["--base", base, "--adapter", adapter, "--merged", merged, "--data", validation,
             "--output", study, "--history", history, "--device", "cpu", "--cap", "4"]
    for step in ("inventory", "evaluate", "intervene", "intervene"):
        execute("scripts/sft_lora_study.py", step, *flags)
    result = json.loads((study / "study-complete.json").read_text(encoding="utf-8"))
    assert result["confirmation_n"] and result["historical_n"] == 1
    assert json.loads((study / "dialogue-summary.json").read_text(encoding="utf-8"))["n"] == 4

    tok, model = load_model(base, adapter, "cpu")
    layer = model.get_base_model().get_submodule("model.layers.0.self_attn.q_proj")
    a, b = layer.lora_A["default"].weight, layer.lora_B["default"].weight
    u, singular, vt = small_svd(a, b, 2)
    torch.testing.assert_close((u * singular) @ vt, 2 * b.double() @ a.double())
    x = torch.randn(2, 5, 16)
    baseline = layer(x)
    with intervene({"q": layer}, [("q", 0)]):
        expected = baseline.double() - (x.double() @ vt[0]).unsqueeze(-1) * singular[0] * u[:, 0]
        torch.testing.assert_close(layer(x), expected.float(), atol=2e-7, rtol=1e-5)
    torch.testing.assert_close(layer(x), baseline, atol=0, rtol=0)
    with intervene({"q": layer}, [("q", None)]):
        torch.testing.assert_close(layer(x), layer.base_layer(x), atol=0, rtol=0)
    prediction = measure(model, tok, examples[0], scorer(), cap=4)
    assert len(prediction["generation"]) == len(prediction["generated_tokens"])
    assert prediction["gold_eos"]["id"] == 2
    assert len(layer.lora_B["default"]._forward_hooks) == 0

    class FakeOSS(Delivery):
        lost_first_readback = False
        adapter_uploads = 0

        def command(self, *args):
            _, source, target, *_ = args
            def translate(value):
                value = str(value)
                return remote_root / value.split("/")[-1] if value.startswith("oss://") else Path(value)
            if str(target).startswith("oss://") and "/adapter-" in str(target):
                self.adapter_uploads += 1
            if str(source).startswith("oss://") and "/adapter-" in str(source) and not self.lost_first_readback:
                self.lost_first_readback = True
                raise OSError("Simulated connection loss after successful upload")
            source, target = translate(source), translate(target)
            if not source.exists():
                raise FileNotFoundError(source)
            shutil.copyfile(source, target)

    remote_root = work / "fake-oss"
    remote_root.mkdir()
    cloud = work / "cloud"
    cloud.mkdir()
    remote = "oss://posttrain/sft-study/fixture-run/"
    delivery = FakeOSS(cloud, "fixture-run", remote, "fake")
    delivery.preflight()
    delivery.submit("adapter", adapter)
    delivery.submit("merged", merged)
    delivery.submit("results", study, compact=True)
    with patch("run_sft_study.time.sleep"):
        assert not delivery.finish()
    assert delivery.lost_first_readback and delivery.adapter_uploads == 1
    delivery.executor.shutdown()
    receiver = work / "receiver"
    cache = receiver / ".cached"
    cache.mkdir(parents=True)

    def copy(_, source, target, *args, **kwargs):
        remote_source = remote_root / source.split("/")[-1]
        if not remote_source.is_file():
            return False
        shutil.copyfile(remote_source, target)
        return True

    with patch.object(receive_sft_study, "copy", copy):
        for tag in ("adapter", "merged", "results"):
            assert receive_sft_study.get_one("fake", remote, receiver, cache, "fixture-run", tag, True)
        assert not receive_sft_study.get_one("fake", remote, receiver, cache, "fixture-run", "unfinished", True)
        assert receive_sft_study.get_one("fake", remote, receiver, cache, "fixture-run", "adapter", True)
    assert (receiver / "merged/model.safetensors").read_bytes() == (merged / "model.safetensors").read_bytes()
    assert (receiver / "results/REPORT.md").is_file()
    assert not list(cache.glob("*-????????????????.zip"))
    print("PASS: SFT step-2 resume to 4, EOS row merge, dialogue traces, SVD, hook ablation, analysis replay, fake OSS roundtrip, Windows extraction")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="sft-study-", dir=args.scratch) as work:
        run(args.root.resolve(), Path(work).resolve())
