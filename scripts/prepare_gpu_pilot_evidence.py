#!/usr/bin/env python3
"""Read an experiment ZIP and publish small evidence without extracting model weights.

Run only after the download is complete. All ZIP members receive a full CRC read.
The archive is input data: archived Python/pickle files are never executed/loaded.
"""
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import stat
import zipfile


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def metrics_in_log(text):
    found = []
    for line in text.replace("\r", "\n").splitlines():
        if line.startswith("{'train_runtime':"):
            value = ast.literal_eval(line)
            if isinstance(value, dict):
                found.append(value)
    if len(found) != 1:
        raise ValueError("Expected one Trainer runtime summary in each selected log")
    return found[0]


def sanitize(value):
    if isinstance(value, str):
        return value.replace("/hy-tmp/Post-Training-Algorithm-Experiment/", "")
    if isinstance(value, dict):
        return {k: sanitize(v) for k, v in value.items()}
    if isinstance(value, list):
        return [sanitize(v) for v in value]
    return value


def prepare(archive, output):
    import numpy as np

    before = archive.stat()
    output.mkdir(parents=True, exist_ok=True)
    source_hashes, inventory, headers = [], [], {}
    with zipfile.ZipFile(archive) as packed:
        entries = packed.infolist()
        names = [v.filename for v in entries]
        if len(names) != len(set(names)):
            raise ValueError("Duplicate ZIP names")
        for entry in entries:
            p = PurePosixPath(entry.filename)
            if p.is_absolute() or ".." in p.parts or "\\" in entry.filename or ":" in entry.filename or stat.S_ISLNK(entry.external_attr >> 16):
                raise ValueError("Unsafe ZIP path/type")
        verified_bytes = 0
        for entry in entries:
            first = b""
            with packed.open(entry) as member:
                while block := member.read(8 * 2**20):
                    if not first:
                        first = block
                    verified_bytes += len(block)
            inventory.append({"path": entry.filename, "bytes": entry.file_size, "crc32": f"{entry.CRC:08x}"})
            if entry.filename.endswith(".safetensors"):
                n = int.from_bytes(first[:8], "little")
                if not 0 < n <= len(first) - 8:
                    raise ValueError("Safetensors header outside first block")
                tensors = {k: v for k, v in json.loads(first[8:8+n]).items() if k != "__metadata__"}
                headers[entry.filename] = {"bytes": entry.file_size, "tensor_count": len(tensors),
                    "parameters": sum(math.prod(v["shape"]) for v in tensors.values()),
                    "dtypes": sorted({v["dtype"] for v in tensors.values()})}
        manifest = json.loads(packed.read("BACKUP_MANIFEST.json"))
        if {r["path"]: r["bytes"] for r in manifest["files"]} != {i.filename: i.file_size for i in entries if i.filename != "BACKUP_MANIFEST.json"}:
            raise ValueError("Backup manifest mismatch")
        for entry in entries:
            if not entry.filename.startswith("outputs/") and entry.filename != "BACKUP_MANIFEST.json":
                source_hashes.append({"path": entry.filename, "bytes": entry.file_size,
                    "sha256": hashlib.sha256(packed.read(entry)).hexdigest()})
        for stage in ("sft", "dpo"):
            prefix = f"outputs/{stage}-mini-zh/"
            for entry in entries:
                rest = entry.filename.removeprefix(prefix)
                if entry.filename.startswith(prefix) and "/" not in rest and rest.endswith(".json"):
                    write_json(output / stage / rest, sanitize(json.loads(packed.read(entry))))
            checkpoints = []
            for entry in entries:
                if re.fullmatch(re.escape(prefix) + r"checkpoint-\d+/trainer_state.json", entry.filename):
                    folder = entry.filename.rsplit("/", 1)[0]
                    trainer_state = json.loads(packed.read(entry))
                    checkpoints.append({"step": trainer_state["global_step"], "max_steps": trainer_state["max_steps"],
                        "folder": folder, "files": [{"name": p.filename[len(folder)+1:], "bytes": p.file_size}
                            for p in entries if p.filename.startswith(folder + "/")]})
            write_json(output / stage / "checkpoints.json", sorted(checkpoints, key=lambda c: c["step"]))
        runs = []
        for name in names:
            if re.fullmatch(r"outputs/cloud-runs/[^/]+/summary.json", name):
                value = json.loads(packed.read(name))
                runs.append({"run_id": name.split("/")[2], "status": value["status"],
                    "started_utc": value["started_utc"], "finished_utc": value.get("finished_utc"),
                    "error": value.get("error"), "steps": [{k: s[k] for k in ("name", "status", "started_utc", "finished_utc", "exit_code") if k in s} for s in value["steps"]]})
        runs.sort(key=lambda r: r["started_utc"])
        passed = [r for r in runs if r["status"] == "passed"]
        if len(passed) != 1:
            raise ValueError("This report expects one complete GPU pilot run")
        success = passed[0]
        original = json.loads(packed.read(f"outputs/cloud-runs/{success['run_id']}/summary.json"))
        success.update(stages=sanitize(original["stages"]), download_sources=original.get("download_sources"))
        write_json(output / "runs.json", runs)
        write_json(output / "success_run.json", success)
        run_prefix = f"outputs/cloud-runs/{success['run_id']}/"
        selected_logs = {s["name"]: next(n for n in names if n.startswith(run_prefix) and n.endswith("-" + s["name"] + ".log")) for s in success["steps"]}
        observations = {"trainer_calls": {}, "warning_reference_precompute": False}
        for name in ("sft-stop-at-2", "sft-resume-and-merge", "dpo-stop-at-2", "dpo-resume-and-merge"):
            text = packed.read(selected_logs[name]).decode("utf-8")
            observations["trainer_calls"][name] = metrics_in_log(text)
            observations["warning_reference_precompute"] |= "None of the inputs have requires_grad=True" in text
        tests = packed.read(selected_logs["offline-tests"]).decode("utf-8")
        observations["offline_tests"] = {"count": int(re.search(r"Ran (\d+) tests", tests)[1]), "passed": bool(re.search(r"^OK$", tests, re.M))}
        cuda_log = packed.read(selected_logs["cuda-and-versions"]).decode("utf-8")
        write_json(output / "cuda.json", json.loads(cuda_log))
        write_json(output / "observations.json", observations)
        write_json(output / "trainer_preparation.json", json.loads(packed.read(run_prefix + "trainer-preparation.json")))
        write_json(output / "data_manifest.json", json.loads(packed.read("data/mini_zh/manifest.json")))
        adapters = {}
        for stage, early in (("sft", 2), ("dpo", 4)):
            prefix = f"outputs/{stage}-mini-zh/"
            a, b, exported = [packed.read(prefix + name + "/adapter_model.safetensors") for name in (f"checkpoint-{early}", "checkpoint-16", "adapter")]
            def arrays(data):
                n = int.from_bytes(data[:8], "little")
                h = json.loads(data[8:8+n])
                if any(v["dtype"] != "F32" for k,v in h.items() if k != "__metadata__"):
                    raise ValueError("Adapter comparison expects F32")
                return {k: np.frombuffer(data, dtype="<f4", count=(v["data_offsets"][1]-v["data_offsets"][0])//4,
                    offset=8+n+v["data_offsets"][0]) for k,v in h.items() if k != "__metadata__"}
            x,y = arrays(a),arrays(b)
            delta2=norm2=0.; changed=changed_tensors=0; maxdiff=0.
            for key in x:
                d = y[key].astype(np.float64)-x[key]
                delta2 += float(np.dot(d,d)); norm2 += float(np.dot(x[key].astype(np.float64),x[key]))
                changed += int(np.count_nonzero(d)); changed_tensors += int(bool(np.any(d)))
                maxdiff = max(maxdiff, float(np.max(np.abs(d))))
            adapters[stage] = {"early_checkpoint_step": early, "final_checkpoint_step": 16,
                "adapter_export_sha256": hashlib.sha256(exported).hexdigest(), "final_checkpoint_adapter_sha256": hashlib.sha256(b).hexdigest(),
                "export_byte_identical_to_final_checkpoint": exported == b, "changed_elements": changed,
                "total_elements": sum(v.size for v in x.values()), "changed_tensors": changed_tensors, "total_tensors": len(x),
                "delta_l2": delta2**.5, "relative_delta_l2": (delta2/norm2)**.5, "max_absolute_delta": maxdiff}
        write_json(output / "adapter_analysis.json", adapters)
        write_json(output / "weight_headers.json", headers)
        write_json(output / "archive_inventory.json", inventory)
        write_json(output / "source_hashes.json", source_hashes)
    after = archive.stat()
    if (before.st_size,before.st_mtime_ns) != (after.st_size,after.st_mtime_ns):
        raise ValueError("Archive changed during analysis")
    write_json(output / "archive_receipt.json", {"archive_name": archive.name, "bytes": before.st_size,
        "members": len(inventory), "uncompressed_bytes": verified_bytes, "crc_all_members_passed": True,
        "backup_manifest_passed": True, "verified_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "scope": "Full archive CRC and member manifest; not full model inference or GPU equivalence testing"})
    print(f"Prepared {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.archive, args.output)
