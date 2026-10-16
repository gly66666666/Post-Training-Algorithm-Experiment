#!/usr/bin/env python
"""Prepare a small Chinese QA baseline from pinned, human-annotated CMRC2018.

No model-generated answers or invented gold labels. Preference negatives are
answers to a different question in the same paragraph, explicitly rule-labelled.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter
import hashlib
import http.client
import gzip
import json
from pathlib import Path
import re
import shutil
import subprocess
import time
import urllib.request

from data_contracts import ROOT, audit_splits, digest, file_sha256, normalized, read_jsonl, require, write_jsonl

REVISION = "c0eb1b6ba219847457e6af3180da722bbeb656af"
BASE = f"https://raw.githubusercontent.com/ymcui/cmrc2018/{REVISION}/"
SOURCE_FILES = {
    "train.json": ("squad-style-data/cmrc2018_train.json", "cd56f7d38f6f4a6f92df2616479bbf134a37bebf"),
    "dev.json": ("squad-style-data/cmrc2018_dev.json", "94c1f2df14a669b0b7b836665d6339a34df8aa97"),
    "LICENCE": ("LICENCE", "3b7b82d0da2db857eda1a798dbd908ea136f07b5"),
    "README_CN.md": ("README_CN.md", "ec2f9e56a67b25bd5cb7335b4daeaf4126f3e4f6"),
}


def fetch_sources(cache, offline=False, no_proxy=False, transport="auto"):
    cache.mkdir(parents=True, exist_ok=True)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({})) if no_proxy else urllib.request.build_opener()
    records = {}
    for local, (remote, expected_blob) in SOURCE_FILES.items():
        path = cache / local
        if not path.exists():
            require(not offline, f"Offline source missing: {path}")
            partial = path.with_suffix(path.suffix + ".download")
            for attempt in range(4):
                try:
                    url = (f"https://api.github.com/repos/ymcui/cmrc2018/git/blobs/{expected_blob}"
                           if expected_blob else
                           f"https://api.github.com/repos/ymcui/cmrc2018/contents/{remote}?ref={REVISION}")
                    position = partial.stat().st_size if partial.exists() else 0
                    headers = {"User-Agent": "posttrain-mini-zh/1.0", "Accept": "application/vnd.github+json",
                               "Accept-Encoding": "gzip"}
                    if position:
                        headers["Range"] = f"bytes={position}-"
                    print(f"[download] {local}, attempt {attempt + 1}", flush=True)
                    curl = shutil.which("curl.exe") or shutil.which("curl")
                    if transport != "urllib" and curl:
                        command = [curl, "--fail", "--location", "--compressed", "--silent", "--show-error",
                                   "--connect-timeout", "10", "--max-time", "240", "--retry", "1",
                                   "-H", "Accept: application/vnd.github+json", "--output", str(partial), url]
                        if no_proxy:
                            command[1:1] = ["--noproxy", "*"]
                        subprocess.run(command, check=True)
                        body = partial.read_bytes()
                    else:
                        require(transport != "curl", "curl is not installed")
                        request = urllib.request.Request(url, headers=headers)
                        with opener.open(request, timeout=40) as response:
                            compressed = response.headers.get("Content-Encoding") == "gzip"
                            append = position > 0 and response.status == 206
                            if append:
                                require(response.headers.get("Content-Range", "").startswith(f"bytes {position}-"), "Invalid download range")
                            with partial.open("ab" if append else "wb") as handle:
                                while True:
                                    try:
                                        chunk = response.read(65536)
                                    except http.client.IncompleteRead as exc:
                                        handle.write(exc.partial)
                                        raise
                                    if not chunk:
                                        break
                                    handle.write(chunk)
                        body = partial.read_bytes()
                        if compressed:
                            body = gzip.decompress(body)
                    # Some GitHub API gateways return the JSON envelope despite Accept.
                    if body.lstrip().startswith(b"{"):
                        envelope = json.loads(body)
                        require("message" not in envelope, f"GitHub API error: {envelope.get('message')}")
                        if envelope.get("encoding") == "base64":
                            body = base64.b64decode(envelope["content"])
                    path.write_bytes(body)
                    partial.unlink(missing_ok=True)
                    break
                except (OSError, http.client.HTTPException, subprocess.CalledProcessError):
                    if attempt == 3:
                        raise
                    print(f"[download retry] {local}: attempt {attempt + 2}", flush=True)
                    time.sleep(1)
        body = path.read_bytes()
        blob = hashlib.sha1(b"blob " + str(len(body)).encode() + b"\0" + body).hexdigest()
        require(expected_blob is None or blob == expected_blob, f"Source integrity failure: {path}")
        records[local] = {"url": BASE + remote, "revision": REVISION,
                          "sha256": file_sha256(path), "git_blob_sha1": blob}
    return records


def prompt(context, question):
    return f"请根据以下材料回答问题，只输出材料中的最短答案，不要解释。\n\n材料：{context}\n\n问题：{question}"


def groups(path, counters):
    obj = json.loads(path.read_text(encoding="utf-8"))
    result = {}
    for article in obj["data"]:
        for paragraph in article["paragraphs"]:
            context = paragraph["context"]
            if not (80 <= len(context) <= 700) or len(re.findall(r"[\u4e00-\u9fff]", context)) < len(context) * 0.3:
                counters["paragraph_length_or_language"] += 1
                continue
            gid = digest(normalized(context))
            qas = []
            for qa in paragraph["qas"]:
                if not (1 <= len(qa["question"]) <= 120):
                    counters["question_length"] += 1
                    continue
                answers = []
                for annotation in qa["answers"]:
                    text, start = annotation["text"], annotation["answer_start"]
                    if context[start:start + len(text)] == text and 1 <= len(text.strip()) <= 60:
                        if text not in answers:
                            answers.append(text)
                if not answers:
                    counters["invalid_or_long_answer"] += 1
                    continue
                qas.append({"qid": qa["id"], "question": qa["question"], "answers": answers})
            if qas and gid not in result:
                result[gid] = {"context": context, "qas": qas, "group_id": gid}
    return result


def metadata(group, qa, split, seed):
    return {"id": f"cmrc2018-{qa['qid']}", "group_id": group["group_id"],
            "prompt_hash": digest(normalized(prompt(group["context"], qa["question"]))),
            "source": "ymcui/cmrc2018", "source_revision": REVISION,
            "source_question_id": qa["qid"], "source_split": split,
            "license": "CC-BY-SA-4.0", "language": "zh", "category": "extractive_qa", "seed": seed}


def preference(group):
    possibilities = []
    for qa in group["qas"]:
        gold = {normalized(a) for a in qa["answers"]}
        for other in group["qas"]:
            if qa["qid"] == other["qid"]:
                continue
            wrong = other["answers"][0]
            wrong_norm = normalized(wrong)
            if any(a in wrong_norm or wrong_norm in a for a in gold):
                continue
            possibilities.append((abs(len(qa["answers"][0]) - len(wrong)), qa["qid"], qa, other))
    if not possibilities:
        return None
    _, _, qa, other = min(possibilities, key=lambda x: (x[0], x[1], x[3]["qid"]))
    return qa, other


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out_dir", default="data/mini_zh")
    ap.add_argument("--cache_dir", default="data/source_cache/cmrc2018")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--no_proxy", action="store_true", help="Ignore stale local proxy settings for public source downloads")
    ap.add_argument("--transport", choices=["auto", "curl", "urllib"], default="auto")
    args = ap.parse_args()
    output, cache = Path(args.out_dir), Path(args.cache_dir)
    require(not output.exists() or not any(output.iterdir()), f"Refusing to overwrite prepared data: {output}; choose a new --out_dir")
    sources = fetch_sources(cache, args.offline, args.no_proxy, args.transport)
    counters = Counter()
    train = groups(cache / "train.json", counters)
    dev = groups(cache / "dev.json", counters)
    for gid in set(train) & set(dev):
        del dev[gid]
        counters["train_dev_context_overlap"] += 1
    order = lambda g: digest([args.seed, g["group_id"]])
    pools = {"train": sorted(train.values(), key=order), "dev": sorted(dev.values(), key=order)}
    used, all_prompts = set(), set()
    splits = {}
    plan = [("pref_train", "train", "preference", 64), ("sft_train", "train", "sft", 128),
            ("pref_validation", "dev", "preference", 16), ("sft_validation", "dev", "sft", 16),
            ("eval_validation", "dev", "eval", 24), ("eval_test", "dev", "eval", 48)]
    for name, source_split, kind, count in plan:
        rows = []
        for group in pools[source_split]:
            if group["group_id"] in used:
                continue
            pair = preference(group) if kind == "preference" else None
            if kind == "preference" and pair is None:
                continue
            qa = pair[0] if pair else min(group["qas"], key=lambda q: q["qid"])
            text = prompt(group["context"], qa["question"])
            p_hash = digest(normalized(text))
            if p_hash in all_prompts:
                continue
            row = metadata(group, qa, source_split, args.seed)
            messages = [{"role": "user", "content": text}]
            if kind == "sft":
                row["messages"] = messages + [{"role": "assistant", "content": qa["answers"][0]}]
            elif kind == "eval":
                row.update(messages=messages, answers=qa["answers"], metric="normalized_em,char_f1")
            else:
                other = pair[1]
                row.update(prompt=messages, chosen=[{"role": "assistant", "content": qa["answers"][0]}],
                           rejected=[{"role": "assistant", "content": other["answers"][0]}],
                           label_method="same_context_answer_swap_v1", label_origin="rule_constructed",
                           rejected_source_question_id=other["qid"], gold_answers=qa["answers"])
            rows.append(row)
            used.add(group["group_id"])
            all_prompts.add(p_hash)
            if len(rows) == count:
                break
        require(len(rows) == count, f"Insufficient eligible groups for {name}: {len(rows)}/{count}")
        splits[name] = rows
    audit_splits(splits)
    output.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, _, kind, _ in plan:
        path = output / f"{name}.jsonl"
        write_jsonl(splits[name], path)
        read_jsonl(path, kind)
        files[path.name] = {"rows": len(splits[name]), "sha256": file_sha256(path), "kind": kind}
    manifest = {"schema_version": 1, "preparation": "cmrc2018_mini_zh_v1", "seed": args.seed,
                "sources": sources, "files": files, "filter_counts": dict(counters),
                "grouping": "NFKC whitespace-normalized paragraph SHA256; disjoint across all six files",
                "scope": "Chinese extractive QA engineering baseline, not a general instruction benchmark",
                "preference_labels": "Rule-constructed answer swaps, not human preference or on-policy samples",
                "metric_note": "Custom normalized EM/character F1; not the official CMRC scorer"}
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "DATA_LICENSE.txt").write_bytes((cache / "LICENCE").read_bytes())
    (output / "README.md").write_text(
        "# CMRC2018 Chinese pilot subset\n\n"
        "Attribution: CMRC2018 authors, https://github.com/ymcui/cmrc2018 .\n\n"
        f"Pinned source commit: `{REVISION}`. License: CC-BY-SA-4.0; see DATA_LICENSE.txt.\n\n"
        "Modifications: filtering, deterministic paragraph-group splits, JSONL conversion and "
        "rule-constructed same-context answer-swap preference pairs. Labels are not human preferences.\n\n"
        "See ../mini_zh.md for provenance, limitations and evaluation protocol.\n", encoding="utf-8")
    print(json.dumps({"out_dir": str(output), "files": files, "filter_counts": dict(counters)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
