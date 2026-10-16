#!/usr/bin/env python
"""标准库仓库检查：语法、玩具数据结构和实验表；不导入训练框架。"""
from __future__ import annotations

import ast
import csv
import json
from pathlib import Path
import statistics
from data_contracts import validate_row

ROOT = Path(__file__).resolve().parent.parent


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read_rows(path: Path) -> list[dict]:
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        require(isinstance(row, dict), f"{path.name}:{line_no}: expected object")
        rows.append(row)
    require(bool(rows), f"{path.name}: dataset is empty")
    return rows


def main() -> int:
    files = sorted((ROOT / "scripts").glob("*.py")) + sorted((ROOT / "tests").glob("*.py"))
    for path in files:
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    print(f"[ok] Python syntax: {len(files)} files")

    sft = read_rows(ROOT / "data" / "toy_sft.jsonl")
    for row in sft:
        validate_row(row, "sft")
        messages = row.get("messages")
        require(isinstance(messages, list) and bool(messages), "SFT: missing messages")
        for msg in messages:
            require(isinstance(msg, dict), "SFT: message must be an object")
            require(msg.get("role") in {"system", "user", "assistant"}, "SFT: invalid role")
            require(isinstance(msg.get("content"), str) and bool(msg["content"]), "SFT: empty content")
        require(any(m["role"] == "assistant" for m in messages), "SFT: missing assistant")
    print(f"[ok] SFT toy rows: {len(sft)} (structure only, not answer correctness)")

    pref = read_rows(ROOT / "data" / "toy_pref.jsonl")
    for row in pref:
        validate_row(row, "preference")
        for key in ("prompt", "chosen", "rejected"):
            require(isinstance(row.get(key), str) and bool(row[key]), f"Preference: missing {key}")
        require(row["chosen"] != row["rejected"], "Preference: identical responses")
    chosen = [len(row["chosen"]) for row in pref]
    rejected = [len(row["rejected"]) for row in pref]
    longer = sum(c > r for c, r in zip(chosen, rejected)) / len(pref)
    print(f"[ok] Preference toy pairs: {len(pref)}")
    print(f"[info] Characters: chosen={statistics.mean(chosen):.3f}, "
          f"rejected={statistics.mean(rejected):.3f}, P(chosen longer)={longer:.3f}")

    with (ROOT / "results" / "ablation.csv").open(encoding="utf-8", newline="") as handle:
        table = list(csv.reader(handle))
    require(len(table) > 1, "Ablation CSV: missing experiment rows")
    header = table[0]
    require(len(header) == len(set(header)), "Ablation CSV: duplicate columns")
    ids = []
    for line_no, row in enumerate(table[1:], 2):
        require(len(row) == len(header), f"Ablation CSV:{line_no}: wrong column count")
        require(bool(row[0]), f"Ablation CSV:{line_no}: missing experiment ID")
        ids.append(row[0])
    require(len(ids) == len(set(ids)), "Ablation CSV: duplicate experiment IDs")
    print(f"[ok] Ablation table: {len(ids)} planned experiments, {len(header)} columns")
    if (ROOT / "data" / "mini_zh" / "manifest.json").exists():
        from importlib import import_module
        report = import_module("00_validate_data").validate_mini(ROOT / "data" / "mini_zh")
        print(f"[ok] Chinese mini data: {report['files']}; split isolation verified")
    else:
        print("[skip] Chinese mini data not prepared; run scripts/00_prepare_mini_zh.py")
    print("[note] These checks do not run Trainer API checks, model downloads, GPU training, or evaluation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
