"""Build the cloud ZIP and compact Windows OSS receiver from an explicit source snapshot."""
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import zipfile
import re

from data_contracts import ROOT, file_sha256, require
from reviewed_cloud import audit

NAME = "Post-Training-SFT-Study"
RECEIVER = ("receive_sft_study.cmd", "receive_sft_study.py", "scripts/sft_study_delivery.py",
            "scripts/run_cloud_pipeline.py", "scripts/training_runtime.py", "scripts/data_contracts.py")


def historical_cases(root):
    result = json.loads((root / "configs/sft_study_history.json").read_text(encoding="utf-8"))
    require(len(result["cases"]) == 5 and all(re.fullmatch(r"[a-f0-9]{64}", row["prompt_hash"])
                                                for row in result["cases"]), "Unexpected historical regression subset")
    require(result["validation_sha256"] == file_sha256(root / "data/reading_zh_reviewed_v3/eval_validation.jsonl"),
            "Historical regression set does not match validation data")
    return result


def normalize(name, data):
    if name.endswith((".sh", ".cmd")):
        data = data.replace(b"\r\n", b"\n")
        if name.endswith(".cmd"):
            data = data.replace(b"\n", b"\r\n")
    return data


def zip_files(output, folder, files, metadata):
    require(not output.exists(), "Choose a new release path")
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = {**metadata, "schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
                "files": [{"path": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
                          for name, data in sorted(files.items())]}
    payload = {**files, "SOURCE_BUNDLE_MANIFEST.json": json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8")}
    temporary = output.with_suffix(".partial")
    with zipfile.ZipFile(temporary, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, data in sorted(payload.items()):
            info = zipfile.ZipInfo(folder + "/" + name)
            info.create_system = 3
            info.external_attr = (0o100755 if name.endswith(".sh") else 0o100644) << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, data)
    with zipfile.ZipFile(temporary) as archive:
        require(archive.testzip() is None and len(archive.infolist()) == len(payload), "Release ZIP CRC/coverage differs")
        require(all(archive.read(folder + "/" + name) == data for name, data in payload.items()), "Release ZIP byte mismatch")
    temporary.rename(output)
    checksum = file_sha256(output)
    output.with_suffix(".zip.sha256").write_text(f"{checksum}  {output.name}\n", encoding="ascii")
    return {"path": str(output), "bytes": output.stat().st_size, "sha256": checksum, "members": len(payload)}


def build(output, root=ROOT):
    reviewed = json.loads((root / "configs/reviewed_session.json").read_text(encoding="utf-8"))
    validation = audit(reviewed, root)
    names = set(RECEIVER) | {
        "start_sft_study.sh", "configs/qwen_base_files.json", "configs/reviewed_session.json",
        "configs/sft_study_dialogues.json", "templates/qwen_chat.jinja",
        "requirements.train.cu124.txt", "requirements.analysis.txt", "requirements.reading.txt",
    }
    pending = ["run_sft_study", "01_sft", "sft_export", "sft_lora_study", "06_eval_mini",
               "check_training_environment", "model_download"]
    runtime = set()
    while pending:
        module = pending.pop()
        name = f"scripts/{module}.py"
        path = root / name
        if name in runtime or not path.is_file():
            continue
        runtime.add(name)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"), filename=name)):
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                pending.append(node.module.split(".")[0])
            elif isinstance(node, ast.Import):
                pending.extend(alias.name.split(".")[0] for alias in node.names)
    names.update(runtime)
    names.update(p.relative_to(root).as_posix() for p in (root / reviewed["data_dir"]).iterdir() if p.is_file())
    files = {}
    for name in sorted(names):
        path = root / name
        require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(root.resolve()), "Unsafe source: " + name)
        files[name] = normalize(name, path.read_bytes())
    files["configs/sft_study_history.json"] = json.dumps(historical_cases(root), ensure_ascii=False, indent=2).encode()
    files["README.md"] = (root / "docs/24-sft-study.md").read_bytes()
    cloud = zip_files(output / "posttrain-sft-study-20261120.zip", NAME, files, {
        "entry": "start_sft_study.sh", "local_entry": "receive_sft_study.cmd", "task": "sft_lora_study",
        "data_validation": validation, "model_weights_included": False, "credentials_included": False,
    })
    local_files = {key: files[key] for key in RECEIVER}
    local_files["README.md"] = files["README.md"]
    receiver = zip_files(output / "receive-sft-study-windows-20261120.zip", "Receive-SFT-Study", local_files,
                         {"entry": "receive_sft_study.cmd"})
    return {"cloud": cloud, "receiver": receiver}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT.parent / "deliverables/2026-11-20-sft-lora-study")
    args = parser.parse_args()
    print(json.dumps(build(args.output.resolve()), ensure_ascii=False, indent=2))
