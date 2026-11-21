"""Verify local model delivery and prepare the final reports and GitHub Release assets."""
import argparse
import filecmp
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
import math
from pathlib import Path
import shutil
import struct
import tempfile
import zipfile

from data_contracts import ROOT, read_jsonl, require
from training_runtime import write_json

RUN = "sft-20261120-01"
RESULTS = ROOT / "results/2026-11-21-sft-lora-study"
HISTORY = ROOT / "experiments/2026-11-17-hengyuan-eos0001-fa8ab9a2"
CHUNK_BYTES = 1536 * 2**20
CHECKPOINT = "checkpoint-384-sft-20261120-01.zip"
CHECKPOINT_SHA = "47937ad1e626480a2477ab3ffa7ad31a6fd2ab1fabc2c250d8b05c610fab795d"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def verified_download(folder):
    receipts = {}
    for tag in ("adapter", "merged", "evaluation", "inventory", "results"):
        receipt = read(folder / "receipts" / (tag + ".json"))
        require(receipt["run_id"] == RUN and receipt["tag"] == tag and receipt["oss_readback_sha256_verified"],
                "Receipt names a different run or unverified archive")
        scope = (folder / tag).resolve()
        files = {entry["path"]: entry for entry in receipt["local_files"]}
        require(len(files) == len(receipt["local_files"]) and set(files) == {
            f.relative_to(scope).as_posix() for f in scope.rglob("*") if f.is_file()}, f"Incomplete or extra files in {tag}")
        for relative, record in files.items():
            file = scope / relative
            require(file.resolve().is_relative_to(scope) and not file.is_symlink() and
                    file.stat().st_size == record["bytes"] and sha(file) == record["sha256"], f"Changed file: {relative}")
        receipts[tag] = {"members": len(files), "oss_archive": receipt["name"], "oss_archive_sha256": receipt["sha256"]}
    checkpoint = folder / CHECKPOINT
    require(sha(checkpoint) == CHECKPOINT_SHA, "Final training checkpoint differs")
    with zipfile.ZipFile(checkpoint) as archive:
        require(archive.testzip() is None, "Checkpoint ZIP CRC differs")
        state = json.loads(archive.read("checkpoint-384/trainer_state.json"))
        require(state["global_step"] == state["max_steps"] == 384, "Checkpoint plan differs")
        for name in ("optimizer.pt", "scheduler.pt", "rng_state.pth", "run_manifest.json", "adapter_model.safetensors"):
            require(archive.getinfo("checkpoint-384/" + name).file_size > 0, f"Empty checkpoint member: {name}")
        with archive.open("checkpoint-384/adapter_model.safetensors") as member:
            require(hashlib.file_digest(member, "sha256").hexdigest() == sha(folder / "adapter/adapter_model.safetensors"),
                    "Checkpoint adapter differs")
    return {"run_id": RUN, "receipts": receipts, "checkpoint_sha256": CHECKPOINT_SHA, "global_step": 384}


def metrics(folder):
    spec = spec_from_file_location("final_scorer", ROOT / "scripts/06_eval_mini.py")
    scorer = module_from_spec(spec)
    spec.loader.exec_module(scorer)
    data = read_jsonl(ROOT / "data/reading_zh_reviewed_v3/eval_validation.jsonl", "eval")
    cases = {row["id"]: row for file in (folder / "evaluation/merged-cases").glob("*.json") for row in [read(file)]}
    predictions = [cases[row["id"]] for row in data]
    score = scorer.score_report(data, predictions)
    result = {key: value for key, value in score.items() if key != "per_question"}
    previous = HISTORY / "analysis/evidence/session/validation"
    comparisons = {}
    for label in ("base", "sft-eos"):
        frozen = RESULTS / ("reference-" + label + ".jsonl")
        source = previous / (label + ".jsonl")
        if source.is_file():
            shutil.copyfile(source, frozen)
        compare = scorer.score_report(data, read_jsonl(frozen))
        pairs = [{key: new[key] - old[key] for key in ("em", "char_f1")} | {"group_id": new["group_id"]}
                 for new, old in zip(score["per_question"], compare["per_question"])]
        comparisons[label] = {key: compare[key] for key in ("em", "char_f1", "finish_reasons")}
        comparisons[label].update(
            changed_text=sum(a["output"] != b["output"] for a, b in zip(score["per_question"], compare["per_question"])),
            gained=sum(row["em"] > 0 for row in pairs), lost=sum(row["em"] < 0 for row in pairs),
            paired_intervals={key: scorer.bootstrap(pairs, key) for key in ("em", "char_f1")})
    inventory = read(folder / "inventory/lora-inventory.json")
    total = sum(row["frobenius"] ** 2 for row in inventory["modules"].values())
    with (folder / "merged/model.safetensors").open("rb") as stream:
        size = struct.unpack("<Q", stream.read(8))[0]
        headers = json.loads(stream.read(size))
    report = {"evaluation": result, "previous_run_models": comparisons,
              "by_source": {source: {"n": len(rows), "correct": sum(cases[r["id"]]["em"] for r in rows)}
                            for source in {r["source_name"] for r in data}
                            for rows in [[r for r in data if r["source_name"] == source]]},
              "lora_parameter_elements": sum(inventory["rank"] * sum(row["shape"]) for row in inventory["modules"].values()),
              "stored_base_parameter_elements": sum(math.prod(row["shape"]) for name, row in headers.items() if name != "__metadata__"),
              "rank_energy_retained": {k: sum(sum(d["sigma"] ** 2 for d in row["directions"][:k])
                                               for row in inventory["modules"].values()) / total for k in (1, 2, 4, 8, 16)}}
    return report, predictions


def collect_evidence(folder, verification):
    results = folder / "results/analysis"
    RESULTS.mkdir(parents=True, exist_ok=True)
    for name in ("evaluation.json", "example-errors.json", "dialogue-summary.json", "lora-inventory.json",
                 "layer-energy.json", "projection-energy.json", "study-complete.json", "study-split.json",
                 "confirmation-plan.json", "screen-summary.json", "intervention-summary.json", "adapter-vs-merged.json",
                 "eos-only-contrast.json"):
        shutil.copyfile(results / name, RESULTS / name)
    for relative, name in (("results/gpu.json", "gpu.json"), ("results/training-choice.json", "training-choice.json"),
                           ("results/configs/sft-batch-8.json", "executed-sft-config.json"),
                           ("adapter/train_metrics.json", "train-metrics.json"),
                           ("adapter/trainer_log_history.json", "trainer-log-history.json"),
                           ("adapter/export.json", "export.json"), ("merged/merge-verification.json", "merge-verification.json")):
        shutil.copyfile(folder / relative, RESULTS / name)
    report, predictions = metrics(folder)
    write_json(RESULTS / "recomputed-metrics.json", report)
    write_json(RESULTS / "local-verification.json", verification)
    from data_contracts import write_jsonl
    write_jsonl(predictions, RESULTS / "validation-predictions.jsonl")
    historical = read(folder / "results/historical-cases.json")
    historical["source"] = "2026-11-17 session fa8ab9a2, five frozen historical regression cases"
    write_json(ROOT / "configs/sft_study_history.json", historical)


def zip_folders(out, scopes, *, stored=False, extras=None):
    compression = zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED
    with zipfile.ZipFile(out, "x", compression=compression, allowZip64=True) as archive:
        for label, source in scopes.items():
            for path in sorted(source.rglob("*")):
                if path.is_file():
                    require(not path.is_symlink() and path.resolve().is_relative_to(source.resolve()), "Unsafe archive member")
                    archive.write(path, label + "/" + path.relative_to(source).as_posix())
        for name, content in (extras or {}).items():
            archive.writestr(name, content)
    with zipfile.ZipFile(out) as archive:
        require(archive.testzip() is None, f"Invalid archive: {out.name}")


def split_file(source, destination):
    parts = []
    with source.open("rb") as stream:
        while block := stream.read(4 * 2**20):
            path = destination / (source.name + f".part{len(parts) + 1:02d}")
            digest = hashlib.sha256()
            part_bytes = 0
            with path.open("xb") as out:
                while block:
                    out.write(block)
                    digest.update(block)
                    part_bytes += len(block)
                    if part_bytes == CHUNK_BYTES:
                        break
                    block = stream.read(min(4 * 2**20, CHUNK_BYTES - part_bytes))
            parts.append({"name": path.name, "bytes": part_bytes, "sha256": digest.hexdigest()})
    return {"name": source.name, "bytes": source.stat().st_size, "sha256": sha(source), "parts": parts}


def assets(folder, destination, licenses):
    destination.mkdir(parents=True, exist_ok=True)
    require(not any(destination.iterdir()), "Use an empty release output directory")
    weights_terms = {"LICENSE-Qwen2.5-1.5B.txt": licenses.read_bytes(),
                     "MODEL-ORIGIN.txt": ("Qwen2.5-1.5B Base by Qwen Team, Apache-2.0, revision "
                                          "8faed761d45a263340a0528343f099c05c9a4323.\n"
                                          "Modified here by Chinese reading-QA LoRA SFT and targeted EOS training.\n")}
    zip_folders(destination / "sft-reader-adapter.zip", {"adapter": folder / "adapter"}, extras=weights_terms)
    zip_folders(destination / "sft-study-raw-evidence.zip",
                {name: folder / name for name in ("evaluation", "inventory", "results", "receipts")})
    with tempfile.TemporaryDirectory(dir=destination, prefix="building-merged-") as temporary:
        combined = Path(temporary) / "sft-reader-merged.zip"
        zip_folders(combined, {"merged": folder / "merged"}, stored=True, extras=weights_terms)
        write_json(destination / "MERGED-PARTS.json", split_file(combined, destination))
    for file in [folder / CHECKPOINT, *(ROOT.parent / "deliverables/2026-11-20-sft-lora-study").glob("*.zip")]:
        shutil.copyfile(file, destination / file.name)
        require(filecmp.cmp(file, destination / file.name, shallow=False), "Archive copy differs")
    (destination / "SHA256SUMS.txt").write_text(
        "".join(f"{sha(file)}  {file.name}\n" for file in sorted(destination.iterdir()) if file.is_file()),
        encoding="ascii")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--qwen-license", type=Path, required=True)
    args = parser.parse_args()
    verification = verified_download(args.download.resolve())
    collect_evidence(args.download.resolve(), verification)
    assets(args.download.resolve(), args.output.resolve(), args.qwen_license)
    print(f"Evidence: {RESULTS}\nRelease assets: {args.output.resolve()}")


if __name__ == "__main__":
    main()
