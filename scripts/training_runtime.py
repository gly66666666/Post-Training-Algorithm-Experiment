"""Run manifests, complete-checkpoint validation and explicit resumption."""
from __future__ import annotations

import json
from importlib.metadata import PackageNotFoundError, version
import re
from pathlib import Path

from data_contracts import digest, file_sha256, require


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def build_manifest(stage, cfg, rows, template, effective):
    versions = {}
    for package in ("torch", "transformers", "trl", "peft", "accelerate", "datasets"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = "unavailable"
    return {"schema_version": 1, "stage": stage, "model": cfg["model"],
            "model_revision": cfg.get("model_revision"), "data_sha256": digest(rows),
            "n_samples": len(rows), "template": template, "peft": cfg.get("peft"),
            "effective_training": effective, "seed": int(cfg.get("seed", 42)), "versions": versions}


def model_files_fingerprint(model_path):
    source = Path(model_path)
    if not source.is_dir():
        return None
    files = set(source.glob("*.safetensors")) | set(source.glob("pytorch_model*.bin"))
    files |= {source / name for name in ("config.json", "generation_config.json", "tokenizer.json",
              "tokenizer_config.json", "special_tokens_map.json", "vocab.json", "merges.txt", "chat_template.jinja")
              if (source / name).is_file()}
    return {path.name: file_sha256(path) for path in sorted(files)}


def weight_files(folder, safe_only=False):
    """Validate weight-file presence/size and every shard reference, without torch."""
    folder = Path(folder)
    names = ("adapter_model.safetensors", "model.safetensors", "pytorch_model.bin")
    indices = ("adapter_model.safetensors.index.json", "model.safetensors.index.json",
               "pytorch_model.bin.index.json")
    paths = {folder / name for name in names if (folder / name).is_file()}
    for name in indices:
        index = folder / name
        if not index.is_file():
            continue
        value = json.loads(index.read_text(encoding="utf-8"))
        mapping = value.get("weight_map") if isinstance(value, dict) else None
        require(isinstance(mapping, dict) and bool(mapping), f"Invalid weight index: {index}")
        for key, reference in mapping.items():
            require(isinstance(key, str) and bool(key) and isinstance(reference, str)
                    and reference not in {"", ".", ".."} and "/" not in reference
                    and "\\" not in reference and ":" not in reference,
                    f"Unsafe/invalid shard reference in {index}: {reference!r}")
            paths.add(folder / reference)
    require(bool(paths), f"No supported weights in {folder}")
    for path in paths:
        require(path.is_file() and path.stat().st_size > 0, f"Missing or empty weight file: {path}")
        require(not safe_only or path.suffix == ".safetensors", f"Expected safetensors weights: {path}")
    return sorted(paths)


def resolve_resume(request, out_dir, manifest):
    output = Path(out_dir)
    if not request:
        occupied = [p for p in output.glob("checkpoint-*") if p.is_dir()]
        occupied += [output / n for n in ("adapter", "merged") if (output / n).exists()]
        require(not occupied, f"Output already contains a run: {output}. Use --resume_from_checkpoint or a new --out_dir")
        if (output / "run_manifest.json").exists():
            previous = json.loads((output / "run_manifest.json").read_text(encoding="utf-8"))
            require(previous == manifest, "Output has a different unfinished run; choose a new --out_dir")
            print("[restart] Same manifest and no checkpoint: restarting from step 0")
        return None
    if str(request).lower() in {"latest", "true"}:
        candidates = [(int(p.name.split("-")[-1]), p) for p in output.glob("checkpoint-*")
                      if p.is_dir() and re.fullmatch(r"checkpoint-\d+", p.name)]
        require(bool(candidates), f"No checkpoint found in {output}")
        checkpoint = max(candidates, key=lambda x: x[0])[1]
    else:
        checkpoint = Path(request)
    require(checkpoint.is_dir(), f"Checkpoint not found: {checkpoint}")
    required = ["trainer_state.json", "optimizer.pt", "scheduler.pt", "rng_state.pth", "run_manifest.json"]
    missing = [name for name in required
               if not (checkpoint / name).is_file() or (checkpoint / name).stat().st_size == 0]
    require(not missing, f"Incomplete checkpoint {checkpoint}: missing/empty {missing}")
    weight_files(checkpoint)
    require(not (checkpoint / "checkpoint-is-incomplete.txt").exists(), f"Interrupted save: {checkpoint}")
    state = json.loads((checkpoint / "trainer_state.json").read_text(encoding="utf-8"))
    require(type(state.get("global_step")) is int and state["global_step"] > 0, "Invalid trainer global_step")
    if re.fullmatch(r"checkpoint-\d+", checkpoint.name):
        require(state["global_step"] == int(checkpoint.name.split("-")[-1]), "Checkpoint step/name mismatch")
    previous = json.loads((checkpoint / "run_manifest.json").read_text(encoding="utf-8"))
    changes = [key for key in set(previous) | set(manifest) if previous.get(key) != manifest.get(key)]
    require(not changes, f"Resume contract changed: {sorted(changes)}. Restore data/config/template or use a new run")
    if (output / "run_manifest.json").exists():
        current = json.loads((output / "run_manifest.json").read_text(encoding="utf-8"))
        require(current == manifest, "Destination run manifest differs")
    return str(checkpoint.resolve())


def runtime_callback(manifest, stop_after_steps=None):
    from transformers import TrainerCallback

    class RunCheckpointCallback(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if stop_after_steps is not None and state.global_step >= stop_after_steps:
                control.should_save = True
                control.should_training_stop = True
            return control

        def on_save(self, args, state, control, **kwargs):
            write_json(Path(args.output_dir) / f"checkpoint-{state.global_step}" / "run_manifest.json", manifest)
            return control

    return RunCheckpointCallback()
