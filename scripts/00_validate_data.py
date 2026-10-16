#!/usr/bin/env python
"""Validate complete JSONL datasets and the prepared mini-ZH split manifest."""
import argparse
import json
from pathlib import Path

from data_contracts import audit_splits, file_sha256, read_jsonl, require


def validate_mini(directory):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    require(manifest.get("preparation") == "cmrc2018_mini_zh_v1", "Unexpected preparation version")
    require(file_sha256(directory / "DATA_LICENSE.txt") == manifest["sources"]["LICENCE"]["sha256"], "Data license file changed")
    splits = {}
    for filename, expected in manifest["files"].items():
        require(Path(filename).name == filename, "Manifest filename must be a basename")
        path = directory / filename
        require(file_sha256(path) == expected["sha256"], f"Modified dataset: {filename}")
        rows = read_jsonl(path, expected["kind"])
        require(len(rows) == expected["rows"], f"Wrong row count: {filename}")
        splits[path.stem] = rows
    counts = audit_splits(splits)
    return {"ok": True, "files": counts, "leakage": "no shared ids, prompts or normalized paragraph groups"}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mini_dir")
    ap.add_argument("--data")
    ap.add_argument("--kind", choices=["sft", "preference", "eval"])
    args = ap.parse_args()
    require(bool(args.mini_dir) != bool(args.data), "Choose either --mini_dir or --data")
    if args.mini_dir:
        report = validate_mini(args.mini_dir)
    else:
        require(bool(args.kind), "--data requires --kind")
        report = {"ok": True, "rows": len(read_jsonl(args.data, args.kind)), "kind": args.kind}
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
