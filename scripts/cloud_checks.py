"""Checks executed by the TRAINING interpreter, independently of the launcher."""
import argparse
import json
from pathlib import Path

from data_contracts import require
from training_runtime import weight_files


def validate_layout(root, configs):
    """This batch entry intentionally supports the two named Chinese pilot outputs."""
    root = Path(root)
    for stage in ("sft", "dpo"):
        expected = root / "outputs" / f"{stage}-mini-zh"
        configured = configs[stage].get("out_dir")
        require(isinstance(configured, str) and (root / configured).resolve() == expected.resolve(),
                f"{stage}: config out_dir must be outputs/{stage}-mini-zh for this batch entry; "
                "use the individual training CLI for custom layouts")
    source = configs["dpo"].get("model")
    require(isinstance(source, str) and (root / source).resolve() ==
            (root / "outputs/sft-mini-zh/merged").resolve(),
            "DPO model must point to this pipeline's outputs/sft-mini-zh/merged")
    print("[ok] pilot output paths and SFT -> DPO model dependency")


def safe_weight_keys(folder):
    from safetensors import safe_open
    folder = Path(folder)
    keys = {}
    for path in weight_files(folder, safe_only=True):
        with safe_open(str(path), framework="pt", device="cpu") as weights:
            keys[path.name] = set(weights.keys())
            require(bool(keys[path.name]), f"Empty weights: {path}")
    for index in folder.glob("*.safetensors.index.json"):
        mapping = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        for key, reference in mapping.items():
            require(key in keys.get(reference, set()), f"Index tensor {key} is missing from {reference}")
        for reference in set(mapping.values()):
            expected = {key for key, value in mapping.items() if value == reference}
            require(keys[reference] == expected, f"Shard/index tensor mismatch: {reference}")
    return keys


def verify_export(output, checkpoint):
    import torch
    from safetensors import safe_open
    from transformers import AutoConfig, AutoTokenizer
    output, checkpoint = Path(output), Path(checkpoint)
    for name in ("adapter", "merged"):
        safe_weight_keys(output / name)
    saved_config = json.loads((checkpoint / "adapter_config.json").read_text(encoding="utf-8"))
    exported_config = json.loads((output / "adapter/adapter_config.json").read_text(encoding="utf-8"))
    require(saved_config == exported_config, "Checkpoint/export adapter configurations differ")
    # Adapter values must be the actual final checkpoint, not an older export.
    with safe_open(str(checkpoint / "adapter_model.safetensors"), framework="pt", device="cpu") as saved:
        with safe_open(str(output / "adapter/adapter_model.safetensors"), framework="pt", device="cpu") as exported:
            require(set(saved.keys()) == set(exported.keys()), "Checkpoint/export adapter tensor names differ")
            for key in saved.keys():
                require(torch.equal(saved.get_tensor(key), exported.get_tensor(key)),
                        f"Stale or changed adapter export: {key}")
    tok = AutoTokenizer.from_pretrained(output / "merged", local_files_only=True, trust_remote_code=False)
    cfg = AutoConfig.from_pretrained(output / "merged", local_files_only=True, trust_remote_code=False)
    require(tok.eos_token == "<|im_end|>" and tok.pad_token == "<|endoftext|>", "Wrong tokenizer EOS/pad")
    require(cfg.eos_token_id == tok.eos_token_id and cfg.pad_token_id == tok.pad_token_id,
            "Model/tokenizer EOS/pad IDs differ")
    generation = output / "merged/generation_config.json"
    if generation.is_file():
        value = json.loads(generation.read_text(encoding="utf-8"))
        require(value.get("eos_token_id", tok.eos_token_id) in (tok.eos_token_id, [tok.eos_token_id])
                and value.get("pad_token_id", tok.pad_token_id) == tok.pad_token_id,
                "Generation/tokenizer EOS/pad IDs differ")
    print("[ok] safe weight headers/shards, final checkpoint adapter, tokenizer and EOS/pad")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    layout = commands.add_parser("layout")
    layout.add_argument("root", type=Path)
    export = commands.add_parser("export")
    export.add_argument("output", type=Path)
    export.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    if args.command == "layout":
        import yaml
        configs = {stage: yaml.safe_load((args.root / f"configs/mini_zh_{stage}.yaml").read_text(encoding="utf-8"))
                   for stage in ("sft", "dpo")}
        validate_layout(args.root, configs)
    else:
        verify_export(args.output, args.checkpoint)


if __name__ == "__main__":
    main()
