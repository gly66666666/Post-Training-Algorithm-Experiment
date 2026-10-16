"""Keep the explicit Qwen token contract across the two supported TRL profiles."""
from importlib.metadata import version

from trl import DPOTrainer

from data_contracts import require


def validate_dpo_loss(section):
    losses = section.get("loss_type", ["sigmoid"])
    losses = [losses] if isinstance(losses, str) else losses
    if version("trl") == "0.22.2":
        require("sigmoid_norm" not in losses,
                "TRL 0.22.2 does not implement sigmoid_norm; use the default training environment for that ablation. "
                "The CUDA 12.4 pilot uses sigmoid; do not silently substitute a different loss.")


def tokenize_text_pair(tokenizer, prompt, chosen, rejected):
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    result = {"prompt_input_ids": prompt_ids}
    for key, text in (("chosen", chosen), ("rejected", rejected)):
        full_ids = tokenizer(prompt + text, add_special_tokens=False)["input_ids"]
        require(full_ids[:len(prompt_ids)] == prompt_ids, "DPO tokenizer merges across the prompt/completion boundary")
        completion = full_ids[len(prompt_ids):]
        require(bool(completion) and completion.count(tokenizer.eos_token_id) == 1,
                "DPO completion must contain exactly one assistant stop token")
        result[key + "_input_ids"] = completion
    return result


class ContractDPOTrainer(DPOTrainer):
    """TRL 0.22 calls tokenize_row; TRL 1.15 has its own conversational tokenizer.

    The older default appends an extra EOS even when a chat template emitted one.
    Preserve the exact rendered sequence instead. Production dependency code is
    not modified, and token IDs are checked again after Trainer preparation.
    """

    @staticmethod
    def tokenize_row(features, processing_class, max_prompt_length=None,
                     max_completion_length=None, add_special_tokens=True):
        require(not add_special_tokens, "Only decoder-only Qwen conversational DPO is supported")
        result = tokenize_text_pair(processing_class, features["prompt"], features["chosen"], features["rejected"])
        if max_prompt_length is not None:
            require(len(result["prompt_input_ids"]) <= max_prompt_length, "DPO prompt exceeds max_prompt_length")
        if max_completion_length is not None:
            require(max(len(result[k + "_input_ids"]) for k in ("chosen", "rejected")) <= max_completion_length,
                    "DPO completion exceeds max_completion_length")
        return result


def check_prepared_dpo(trainer, tokenizer, rows, validation, max_length):
    reports = {}
    for name, dataset, source in (("train", trainer.train_dataset, rows),
                                  ("validation", trainer.eval_dataset, validation)):
        if not source:
            continue
        require(len(dataset) == len(source), "DPO preparation changed the number of rows")
        maximum, max_prompt = 0, 0
        for prepared, row in zip(dataset, source):
            prompt = tokenizer.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=True)
            completions = {}
            for key in ("chosen", "rejected"):
                full = tokenizer.apply_chat_template(row["prompt"] + row[key], tokenize=False)
                require(full.startswith(prompt), "DPO rendered prefix changed")
                completions[key] = full[len(prompt):]
            expected = tokenize_text_pair(tokenizer, prompt, completions["chosen"], completions["rejected"])
            for key, target in expected.items():
                modern = key.replace("_input_ids", "_ids")
                actual = prepared[key] if key in prepared else prepared.get(modern)
                require(actual == target, f"{name}/{row.get('id')}: DPO {key} differs from the shared template")
            plen = len(expected["prompt_input_ids"])
            length = max(plen + len(expected[k + "_input_ids"]) for k in ("chosen", "rejected"))
            require(length <= max_length, "DPO prepared sequence exceeds max_length")
            maximum, max_prompt = max(maximum, length), max(max_prompt, plen)
        reports[name] = {"ok": True, "checked_rows": len(source), "max_tokens": maximum,
                         "max_prompt_tokens": max_prompt, "extra_eos_tokens": 0, "truncated_rows": 0}
    return reports
