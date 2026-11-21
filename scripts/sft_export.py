"""Check the SFT adapter and export a verified merged model from its pinned base."""
import argparse
import json
from pathlib import Path
import uuid

from data_contracts import require
from sft_lora_study import load_model
from training_runtime import weight_files, write_json


def eos_storage(base, adapter, merged=None):
    import torch
    from safetensors import safe_open
    from transformers import AutoConfig, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(adapter, local_files_only=True, trust_remote_code=False)
    eos = tokenizer.eos_token_id
    config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    require(tokenizer.eos_token == "<|im_end|>" and config["trainable_token_indices"] == [eos], "EOS tokenizer differs")
    weight_key = "model.embed_tokens.weight"
    with safe_open(str(base / "model.safetensors"), framework="pt") as weights:
        original = weights.get_slice(weight_key)[eos:eos + 1]
    with safe_open(str(adapter / "adapter_model.safetensors"), framework="pt") as weights:
        learned = [weights.get_tensor(key) for key in weights.keys() if "trainable_tokens_delta" in key]
        require(len(learned) == 1 and learned[0].shape == original.shape and torch.isfinite(learned[0]).all(),
                "Expected a finite targeted EOS row in the adapter")
        target = learned[0].to(original.dtype)
    require(not torch.equal(original, target), "Learned EOS row did not change at export precision")
    if merged:
        config = AutoConfig.from_pretrained(merged, local_files_only=True, trust_remote_code=False)
        tok = AutoTokenizer.from_pretrained(merged, local_files_only=True, trust_remote_code=False)
        require(config.tie_word_embeddings and config.eos_token_id == tok.eos_token_id == eos
                and config.pad_token_id == tok.pad_token_id, "Merged EOS/PAD/shared embedding contract differs")
        files = weight_files(merged, safe_only=True)
        require(files == [merged / "model.safetensors"], "Expected the single Qwen 1.5B safetensors file")
        with safe_open(str(files[0]), framework="pt") as weights:
            require("lm_head.weight" not in weights.keys()
                    and torch.equal(weights.get_slice(weight_key)[eos:eos + 1], target),
                    "Merged shared EOS weight differs from final adapter")
    return {"eos_token_id": eos, "changed_at_export_precision": True,
            "row_l2_change": float((target.float() - original.float()).norm())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["adapter", "merged"])
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    for arg in ("base", "adapter", "merged"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    if args.action == "adapter":
        write_json(args.adapter / "eos-verification.json", eos_storage(args.base, args.adapter))
        return
    if args.merged.exists():
        eos_storage(args.base, args.adapter, args.merged)
        require((args.merged / "merge-verification.json").is_file(), "Merged export has no completion marker")
        return
    tokenizer, model = load_model(args.base, args.adapter, args.device)
    temporary = args.merged.with_name("merged-staging-" + uuid.uuid4().hex[:6])
    merged = model.merge_and_unload(safe_merge=True)
    require(merged.get_input_embeddings().weight.data_ptr() == merged.get_output_embeddings().weight.data_ptr(),
            "Merge broke embedding/LM-head weight sharing")
    merged.config.use_cache = True
    merged.save_pretrained(temporary, safe_serialization=True)
    tokenizer.save_pretrained(temporary)
    write_json(temporary / "merge-verification.json", eos_storage(args.base, args.adapter, temporary))
    temporary.rename(args.merged)


if __name__ == "__main__":
    main()
