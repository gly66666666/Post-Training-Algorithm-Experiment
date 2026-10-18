"""One explicit Qwen text-chat contract for SFT, DPO and generation."""
from __future__ import annotations

from pathlib import Path

from data_contracts import ROOT, digest, require

TEMPLATE_PATH = ROOT / "templates" / "qwen_chat.jinja"


def configure_tokenizer(tokenizer, model=None):
    template = TEMPLATE_PATH.read_text(encoding="utf-8")
    for token in ("<|im_start|>", "<|im_end|>", "<|endoftext|>"):
        require(token in tokenizer.get_vocab(), f"Tokenizer lacks required Qwen token: {token}")
    tokenizer.chat_template = template
    tokenizer.eos_token = "<|im_end|>"
    tokenizer.pad_token = "<|endoftext|>"
    if model is not None:
        model.config.eos_token_id = tokenizer.eos_token_id
        model.config.pad_token_id = tokenizer.pad_token_id
        model.generation_config.eos_token_id = tokenizer.eos_token_id
        model.generation_config.pad_token_id = tokenizer.pad_token_id
    return {"template_sha256": digest(template), "eos_token": tokenizer.eos_token,
            "pad_token": tokenizer.pad_token, "template_path": TEMPLATE_PATH.relative_to(ROOT).as_posix()}


def validate_tokenized_rows(tokenizer, rows, kind, max_length, assistant_only=True):
    """Fail before model allocation on truncation, empty supervision or boundary mismatch."""
    lengths, supervision = [], []
    for row in rows:
        if kind == "eval":
            enc = tokenizer.apply_chat_template(row["messages"], tokenize=True, return_dict=True,
                                                add_generation_prompt=True)
            lengths.append(len(enc["input_ids"]))
        elif kind == "sft":
            enc = tokenizer.apply_chat_template(row["messages"], tokenize=True, return_dict=True,
                                                return_assistant_tokens_mask=True)
            ids, mask = enc["input_ids"], enc.get("assistant_masks")
            require(mask is not None and len(mask) == len(ids), f"{row.get('id')}: missing assistant mask")
            require(0 < sum(mask) < len(ids), f"{row.get('id')}: invalid assistant mask")
            end_positions = [i for i, t in enumerate(ids) if t == tokenizer.eos_token_id]
            roles = [m["role"] for m in row["messages"]]
            if roles[0] != "system":
                roles.insert(0, "system")
            require(len(end_positions) == len(roles), f"{row.get('id')}: unexpected turn boundaries")
            require(all(bool(mask[i]) == (role == "assistant") for i, role in zip(end_positions, roles)),
                    f"{row.get('id')}: stop-token mask differs from role boundaries")
            lengths.append(len(ids))
            supervision.append(sum(mask) if assistant_only else len(ids))
        else:
            prompt = tokenizer.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=True)
            for key in ("chosen", "rejected"):
                full = tokenizer.apply_chat_template(row["prompt"] + row[key], tokenize=False)
                require(full.startswith(prompt), f"{row.get('id')}: preference prefix mismatch")
                ids = tokenizer(full, add_special_tokens=False)["input_ids"]
                lengths.append(len(ids))
                require(tokenizer.eos_token_id in ids, "Preference missing stop token")
    require(max(lengths) <= max_length,
            f"Token length {max(lengths)} exceeds max_length={max_length}; filter or increase length explicitly")
    return {"ok": True, "rows": len(rows), "max_tokens": max(lengths),
            "mean_tokens": round(sum(lengths) / len(lengths), 2),
            "min_supervised_tokens": min(supervision) if supervision else None,
            "truncated_rows": 0}


def check_actual_sft_batch(trainer, assistant_only, raw_rows=None, raw_validation=None):
    """Audit every real collated row, with optional independent raw-template comparison.

    No model forward or large stacked dataset is needed. Packing is unsupported by
    this strict row-preserving audit; production configurations already disable it.
    """
    import torch
    tokenizer = trainer.processing_class
    result = {"ok": True, "checked_rows": 0, "supervised_tokens": 0, "splits": {}}
    for split, dataset, original in (("train", trainer.train_dataset, raw_rows),
                                      ("validation", trainer.eval_dataset, raw_validation)):
        if dataset is None:
            continue
        if original is not None:
            require(len(dataset) == len(original), f"{split}: prepared row count differs")
        count = supervised = eos_count = 0
        for start in range(0, len(dataset), 8):
            examples = [dataset[i] for i in range(start, min(start + 8, len(dataset)))]
            batch = trainer.data_collator(examples)
            labels, ids, attention = batch["labels"], batch["input_ids"], batch["attention_mask"]
            require(not bool(((attention == 0) & (labels != -100)).any().item()), "Padding is supervised")
            for j, example in enumerate(examples):
                active = attention[j].bool(); row_ids, row_labels = ids[j][active], labels[j][active]
                require(bool((row_labels != -100).any().item()), f"{split}:{start+j}: empty supervision")
                mask = example.get("assistant_masks")
                if original is not None:
                    enc = tokenizer.apply_chat_template(original[start+j]["messages"], tokenize=True,
                        return_dict=True, return_assistant_tokens_mask=True)
                    require(row_ids.tolist() == enc["input_ids"], f"{split}:{start+j}: tokenization/truncation mismatch")
                    mask = enc["assistant_masks"]
                if assistant_only:
                    require(mask is not None, "Actual assistant mask missing")
                    expected = torch.tensor(mask, dtype=torch.bool, device=row_labels.device)
                    require(len(expected) == len(row_labels) and torch.equal(row_labels != -100, expected),
                            f"{split}:{start+j}: actual labels differ from assistant mask")
                require(torch.equal(row_labels[row_labels != -100], row_ids[row_labels != -100]), "Label token mismatch")
                stops = ((row_ids == tokenizer.eos_token_id) & (row_labels != -100)).sum().item()
                require(stops > 0, f"{split}:{start+j}: no supervised assistant EOS")
                count += 1; supervised += int((row_labels != -100).sum()); eos_count += int(stops)
        result["splits"][split] = {"checked_rows": count, "supervised_tokens": supervised, "supervised_eos": eos_count,
            "raw_template_compared": original is not None}
        result["checked_rows"] += count; result["supervised_tokens"] += supervised
    return result
