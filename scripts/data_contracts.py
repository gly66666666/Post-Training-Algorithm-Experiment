"""Shared, dependency-free JSONL contracts and split-leakage checks."""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPECIAL = ("<|im_start|>", "<|im_end|>", "<|endoftext|>")


def canonical(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(value) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def normalized(text: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text)).casefold()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def valid_text(value, where):
    require(isinstance(value, str) and bool(value.strip()), f"{where}: expected non-empty text")
    require(not any(t in value for t in SPECIAL), f"{where}: embedded chat control token")


def validate_messages(messages, *, ending="assistant", where="messages"):
    require(isinstance(messages, list) and bool(messages), f"{where}: expected messages list")
    offset = int(isinstance(messages[0], dict) and messages[0].get("role") == "system")
    for i, message in enumerate(messages):
        require(isinstance(message, dict), f"{where}[{i}]: expected object")
        expected = "system" if offset and i == 0 else ("user" if (i - offset) % 2 == 0 else "assistant")
        require(message.get("role") == expected, f"{where}[{i}]: expected role {expected}")
        valid_text(message.get("content"), f"{where}[{i}].content")
    require(messages[-1]["role"] == ending, f"{where}: must end with {ending}")
    require(any(m["role"] == "user" for m in messages), f"{where}: missing user")


def as_preference(row):
    """Upgrade legacy strings to conversational fields, without pre-rendering."""
    result = dict(row)
    for key in ("prompt", "chosen", "rejected"):
        value = result.get(key)
        if isinstance(value, str):
            result[key] = [{"role": "user" if key == "prompt" else "assistant", "content": value}]
    return result


def validate_row(row, kind, where="row"):
    require(isinstance(row, dict), f"{where}: expected object")
    if kind == "sft":
        validate_messages(row.get("messages"), where=f"{where}.messages")
    elif kind == "preference":
        pref = as_preference(row)
        validate_messages(pref.get("prompt"), ending="user", where=f"{where}.prompt")
        for key in ("chosen", "rejected"):
            messages = pref.get(key)
            require(isinstance(messages, list) and len(messages) == 1, f"{where}.{key}: one assistant message required")
            require(isinstance(messages[0], dict) and messages[0].get("role") == "assistant", f"{where}.{key}: expected assistant")
            valid_text(messages[0].get("content"), f"{where}.{key}")
        require(normalized(pref["chosen"][0]["content"]) != normalized(pref["rejected"][0]["content"]),
                f"{where}: identical preference answers")
    elif kind == "eval":
        validate_messages(row.get("messages"), ending="user", where=f"{where}.messages")
        answers = row.get("answers")
        require(isinstance(answers, list) and bool(answers), f"{where}: missing gold answers")
        for answer in answers:
            valid_text(answer, f"{where}.answers")
    else:
        raise ValueError(f"Unknown data kind: {kind}")


def read_jsonl(path, kind=None):
    rows, ids = [], set()
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        require(bool(line.strip()), f"{path}:{line_no}: blank JSONL line")
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no}: invalid JSON: {exc.msg}") from exc
        require(isinstance(row, dict), f"{path}:{line_no}: expected object")
        if kind:
            validate_row(row, kind, f"{path}:{line_no}")
        if "id" in row:
            require(isinstance(row["id"], str) and bool(row["id"]), f"{path}:{line_no}: invalid id")
            require(row["id"] not in ids, f"{path}:{line_no}: duplicate id")
            ids.add(row["id"])
        rows.append(row)
    require(bool(rows), f"{path}: empty dataset")
    return rows


def write_jsonl(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8", newline="\n")


def audit_splits(splits):
    """Each mapping value is a list of rows; reject shared ids, prompts or groups."""
    seen = {"id": {}, "group_id": {}, "prompt_hash": {}}
    for split, rows in splits.items():
        for row in rows:
            for key in seen:
                value = row.get(key)
                require(bool(value), f"{split}: missing {key}")
                owner = seen[key].get(value)
                require(owner is None or owner == split, f"Split leakage: {key} shared by {owner} and {split}")
                seen[key][value] = split
    return {name: len(rows) for name, rows in splits.items()}
