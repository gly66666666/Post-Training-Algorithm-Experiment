"""Optional real-artifact audit after run_cpu_integration.py --direct.

Pass --fixture outputs/cpu-integration-<id>. Only scratch copies are corrupted.
No network, GPU, or pretrained model download is used.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from data_contracts import file_sha256, require
from run_cloud_pipeline import LoggedRunner, STAGES, run_stage
from training_runtime import write_json


def snapshot(folder):
    return {path.relative_to(folder).as_posix(): file_sha256(path)
            for path in folder.rglob("*") if path.is_file()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    args = parser.parse_args()
    fixture = args.fixture.resolve()
    require((fixture / "verification.json").is_file(), "Use a completed CPU integration fixture")
    work = ROOT / "outputs/verification" / ("cloud-audit-" + uuid.uuid4().hex[:8])
    environment = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONUTF8="1", PYTHONUNBUFFERED="1")
    runner = LoggedRunner(ROOT, work, environment)
    before = snapshot(fixture)
    for stage in ("sft", "dpo"):
        STAGES[stage] = (f"scripts/{'01_sft.py' if stage == 'sft' else '05_dpo.py'}",
                         str(fixture / f"{stage}.yaml"), str(fixture / f"{stage}-resumed"))
        runner.summary["stages"][stage] = run_stage(ROOT, Path(sys.executable), stage, runner.step, check_only=True)
    require(all("resume-and-merge" not in item["name"] and "stop-at-2" not in item["name"]
                for item in runner.summary["steps"]), "Completed run unexpectedly started training")
    require(snapshot(fixture) == before, "Read-only validation changed the original fixture")

    source = fixture / "sft-resumed"
    scratch = work / "corrupted-copy"
    shutil.copytree(source, scratch)
    adapter = scratch / "adapter/adapter_model.safetensors"
    from safetensors.torch import load_file, save_file
    # Clone to release safetensors' file mapping before replacing the Windows file.
    tensors = {key: value.clone() for key, value in load_file(str(adapter)).items()}
    first = next(iter(tensors))
    tensors[first].reshape(-1)[0] += 0.25
    save_file(tensors, str(adapter))
    negative = {}

    def rejected(name, message):
        command = [sys.executable, "-O", "scripts/cloud_checks.py", "export", str(scratch), str(scratch / "checkpoint-4")]
        try:
            runner.step(name, command)
        except RuntimeError:
            item = runner.summary["steps"][-1]
            require(message in Path(item["log"]).read_text(encoding="utf-8"), f"Wrong failure: {name}")
            item.update(status="expected_failure", expected_failure=True)
            negative[name] = True
        else:
            raise ValueError(f"Negative audit incorrectly passed: {name}")

    rejected("stale-adapter-rejected", "Stale or changed adapter export")
    shutil.copyfile(source / "adapter/adapter_model.safetensors", adapter)
    index = scratch / "merged/model.safetensors.index.json"
    write_json(index, {"weight_map": {"missing.tensor": "model.safetensors"}})
    rejected("wrong-index-tensor-rejected", "Index tensor missing.tensor is missing")
    write_json(index, {"weight_map": {"layer.weight": "missing-shard.safetensors"}})
    rejected("missing-shard-rejected", "Missing or empty weight file")
    index.unlink()
    config = scratch / "merged/config.json"
    value = json.loads(config.read_text(encoding="utf-8"))
    value["eos_token_id"] = 999
    write_json(config, value)
    rejected("wrong-eos-rejected", "Model/tokenizer EOS/pad IDs differ")
    require(snapshot(fixture) == before, "Negative checks changed the original fixture")
    report = {"scope": "tiny random CPU model; no Linux CUDA acceptance", "fixture": str(fixture),
              "completed_stages": runner.summary["stages"], "original_files_unchanged": True,
              "optimized_python_negative_checks": negative}
    write_json(work / "verification.json", report)
    runner.summary.update(status="passed", expected_negative_checks=negative)
    runner.save()
    print(json.dumps({"work_dir": str(work), "verification": report}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
