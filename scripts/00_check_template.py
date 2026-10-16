#!/usr/bin/env python
"""CPU tokenizer-only verification; downloads no model weights."""
import argparse
import json

from chat_contract import configure_tokenizer, validate_tokenized_rows
from data_contracts import as_preference, read_jsonl
from training_runtime import write_json


def main():
    from transformers import AutoTokenizer
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--revision")
    ap.add_argument("--data", required=True)
    ap.add_argument("--kind", choices=["sft", "preference", "eval"], required=True)
    ap.add_argument("--max_length", type=int, default=1536)
    ap.add_argument("--report", default="outputs/template-check.json")
    ap.add_argument("--local_files_only", action="store_true")
    args = ap.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, revision=args.revision,
                                             local_files_only=args.local_files_only, trust_remote_code=False)
    contract = configure_tokenizer(tokenizer)
    rows = read_jsonl(args.data, args.kind)
    if args.kind == "preference":
        rows = [as_preference(r) for r in rows]
    report = {"contract": contract, **validate_tokenized_rows(tokenizer, rows, args.kind, args.max_length)}
    if args.kind == "sft":
        encoded = tokenizer.apply_chat_template(rows[0]["messages"], return_dict=True,
                                                return_assistant_tokens_mask=True)
        report["first_supervised_text"] = tokenizer.decode([t for t, m in zip(encoded["input_ids"], encoded["assistant_masks"]) if m])
    write_json(args.report, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
