#!/usr/bin/env python
"""Generate, score and compare held-out Chinese QA outputs.

The dependency-free scorer uses custom normalized EM / character multiset F1.
It is not the official CMRC2018 scorer and does not implement LLM judging.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re
import unicodedata

from data_contracts import digest, file_sha256, read_jsonl, require
from training_runtime import model_files_fingerprint, write_json

METRIC_VERSION = "mini_zh_normalized_em_char_f1_v1"


def normalize_answer(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold()
                   if not c.isspace() and not unicodedata.category(c).startswith("P"))


def answer_scores(output, references):
    prediction = normalize_answer(output)
    exact, f1 = 0.0, 0.0
    for answer in references:
        gold = normalize_answer(answer)
        exact = max(exact, float(prediction == gold))
        if prediction and gold:
            overlap = sum((Counter(prediction) & Counter(gold)).values())
            f1 = max(f1, 2 * overlap / (len(prediction) + len(gold)))
    return {"em": exact, "char_f1": f1}


def scored_rows(data, predictions):
    expected = {r["id"]: r for r in data}
    by_id = {}
    for row in predictions:
        require(row.get("id") in expected, f"Unknown prediction id: {row.get('id')}")
        require(row["id"] not in by_id, f"Duplicate prediction id: {row['id']}")
        require(isinstance(row.get("output"), str), f"Missing output text: {row['id']}")
        require(row.get("prompt_hash") == expected[row["id"]]["prompt_hash"], "Prediction prompt hash mismatch")
        by_id[row["id"]] = row
    require(set(by_id) == set(expected), f"Missing predictions: {len(set(expected) - set(by_id))}")
    return [{"id": r["id"], "group_id": r["group_id"],
             **answer_scores(by_id[r["id"]]["output"], r["answers"]),
             "output": by_id[r["id"]]["output"], "answers": r["answers"],
             "finish_reason": by_id[r["id"]].get("finish_reason", "unknown")} for r in data]


def bootstrap(rows, key, seed=42, repetitions=2000):
    require(repetitions > 0, "bootstrap repetitions must be positive")
    groups = {}
    for row in rows:
        groups.setdefault(row["group_id"], []).append(row[key])
    values, rng, samples = list(groups.values()), random.Random(seed), []
    for _ in range(repetitions):
        draw = [rng.choice(values) for _ in values]
        samples.append(sum(sum(g) for g in draw) / sum(len(g) for g in draw) * 100)
    samples.sort()
    return [samples[int(repetitions * 0.025)], samples[min(repetitions - 1, int(repetitions * 0.975))]]


def score_report(data, predictions, seed=42, repetitions=2000):
    rows = scored_rows(data, predictions)
    return {"metric_version": METRIC_VERSION, "n": len(rows), "bootstrap_unit": "paragraph_group",
            "bootstrap_repetitions": repetitions, "seed": seed,
            "em": sum(r["em"] for r in rows) / len(rows) * 100,
            "char_f1": sum(r["char_f1"] for r in rows) / len(rows) * 100,
            "em_ci95": bootstrap(rows, "em", seed, repetitions),
            "char_f1_ci95": bootstrap(rows, "char_f1", seed, repetitions),
            "mean_output_characters": sum(len(r["output"]) for r in rows) / len(rows),
            "finish_reasons": dict(Counter(r["finish_reason"] for r in rows)),
            "per_question": rows}


def generate(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from chat_contract import configure_tokenizer

    data = read_jsonl(args.data, "eval")
    require(args.max_new_tokens > 0 and args.max_input_tokens > 0, "Token limits must be positive")
    require(not (Path(args.model) / "adapter_config.json").exists(), "Use merged model weights for evaluation")
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision, trust_remote_code=False)
    template = configure_tokenizer(tokenizer)
    source = Path(args.model)
    model_fingerprint = model_files_fingerprint(source)
    if not source.is_dir():
        require(bool(re.fullmatch(r"[0-9a-f]{40}", args.revision or "")), "Remote evaluation models require a full --revision commit SHA")
    meta = {"model": str(source.resolve()) if source.is_dir() else args.model, "revision": args.revision,
            "weights": model_fingerprint, "data_sha256": file_sha256(args.data), "template": template,
            "decoding": {"do_sample": False, "max_new_tokens": args.max_new_tokens,
                         "max_input_tokens": args.max_input_tokens}, "seed": args.seed}
    output, seen = Path(args.output), set()
    if output.exists() or args.resume:
        require(args.resume, "Prediction output exists; use --resume or a new --output")
        saved = json.loads(output.with_suffix(".meta.json").read_text(encoding="utf-8"))
        require(saved == meta, "Generation resume metadata differs")
        ids = {r["id"]: r for r in data}
        cached = read_jsonl(output) if output.exists() and output.stat().st_size else []
        for row in cached:
            require(row.get("id") in ids and row["id"] not in seen, "Unknown/duplicate cached prediction")
            require(isinstance(row.get("output"), str), "Malformed cached output")
            require(row.get("prompt_hash") == ids[row["id"]]["prompt_hash"], "Cached prompt changed")
            seen.add(row["id"])
    else:
        write_json(output.with_suffix(".meta.json"), meta)
    if len(seen) == len(data):
        print(f"[complete] {output}: all {len(data)} predictions already present")
        return
    encoded = {}
    for row in data:
        inputs = tokenizer.apply_chat_template(row["messages"], add_generation_prompt=True, tokenize=True,
                                               return_dict=True, return_tensors="pt")
        require(inputs["input_ids"].shape[1] <= args.max_input_tokens, f"Input too long: {row['id']}; no silent truncation")
        encoded[row["id"]] = {k: v for k, v in inputs.items() if k in ("input_ids", "attention_mask")}
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, dtype=dtype,
                                               attn_implementation="sdpa").to(device).eval()
    configure_tokenizer(tokenizer, model)
    torch.manual_seed(args.seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a", encoding="utf-8", newline="\n") as handle, torch.inference_mode():
        for row in data:
            if row["id"] in seen:
                continue
            inputs = {k: v.to(device) for k, v in encoded[row["id"]].items()}
            tokens = model.generate(**inputs, do_sample=False, max_new_tokens=args.max_new_tokens,
                                    eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
                                    use_cache=True)[0, inputs["input_ids"].shape[1]:].tolist()
            prediction = {"id": row["id"], "prompt_hash": row["prompt_hash"],
                          "output": tokenizer.decode(tokens, skip_special_tokens=True),
                          "output_tokens": len(tokens), "input_tokens": inputs["input_ids"].shape[1],
                          "finish_reason": "stop" if tokens and tokens[-1] == tokenizer.eos_token_id else "length"}
            handle.write(json.dumps(prediction, ensure_ascii=False) + "\n")
            handle.flush()
            print(f"[generated] {row['id']}")
    print(f"[saved] {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate")
    gen.add_argument("--model", required=True)
    gen.add_argument("--revision")
    gen.add_argument("--data", required=True)
    gen.add_argument("--output", required=True)
    gen.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    gen.add_argument("--max_new_tokens", type=int, default=64)
    gen.add_argument("--max_input_tokens", type=int, default=1536)
    gen.add_argument("--seed", type=int, default=42)
    gen.add_argument("--resume", action="store_true")
    for command in ("score", "compare"):
        p = sub.add_parser(command)
        p.add_argument("--data", required=True)
        p.add_argument("--output", required=True)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--bootstrap", type=int, default=2000)
        if command == "score":
            p.add_argument("--predictions", required=True)
        else:
            p.add_argument("--left", required=True)
            p.add_argument("--right", required=True)
    args = parser.parse_args()
    if args.command == "generate":
        generate(args)
        return
    data = read_jsonl(args.data, "eval")
    if args.command == "score":
        result = score_report(data, read_jsonl(args.predictions), args.seed, args.bootstrap)
    else:
        left = scored_rows(data, read_jsonl(args.left))
        right = scored_rows(data, read_jsonl(args.right))
        paired = [{"group_id": l["group_id"], "em": r["em"] - l["em"], "char_f1": r["char_f1"] - l["char_f1"]}
                  for l, r in zip(left, right)]
        result = {"metric_version": METRIC_VERSION, "n": len(paired), "direction": "right_minus_left",
                  "left": args.left, "right": args.right, "seed": args.seed,
                  "bootstrap_repetitions": args.bootstrap, "bootstrap_unit": "paragraph_group"}
        for key in ("em", "char_f1"):
            result[key + "_delta_points"] = sum(r[key] for r in paired) / len(paired) * 100
            result[key + "_delta_ci95"] = bootstrap(paired, key, args.seed, args.bootstrap)
    result["data_sha256"] = file_sha256(args.data)
    write_json(args.output, result)
    print(json.dumps({k: v for k, v in result.items() if k != "per_question"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
