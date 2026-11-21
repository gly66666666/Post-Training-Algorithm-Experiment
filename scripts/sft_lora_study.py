"""Read-only LoRA decomposition and paired interventions on a frozen SFT export."""
import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager, nullcontext
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import re

from data_contracts import ROOT, digest, file_sha256, read_jsonl, require
from training_runtime import model_files_fingerprint, write_json

TARGETS = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
ADAPTER = "default"


def scorer():
    spec = importlib.util.spec_from_file_location("sft_scoring", ROOT / "scripts/06_eval_mini.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def small_svd(a, b, scale):
    import torch
    # BA = Qb (Rb Ra.T) Qa.T. Only the rank-size core needs an SVD.
    a, b = a.detach().cpu().double(), b.detach().cpu().double()
    qb, rb = torch.linalg.qr(b, mode="reduced")
    qa, ra = torch.linalg.qr(a.T, mode="reduced")
    u, s, vt = torch.linalg.svd(scale * (rb @ ra.T), full_matrices=False)
    return qb @ u, s, vt @ qa.T


def inspect_adapter(adapter, base, output):
    import torch
    from safetensors import safe_open

    config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    base_config = json.loads((base / "config.json").read_text(encoding="utf-8"))
    require(not any(config.get(key) for key in ("use_dora", "use_rslora", "rank_pattern", "alpha_pattern", "fan_in_fan_out"))
            and config.get("bias", "none") == "none", "Expected ordinary uniform LoRA")
    rank = config["r"]
    scale = config["lora_alpha"] / rank
    modules = {}
    with safe_open(str(adapter / "adapter_model.safetensors"), framework="pt") as weights, \
         safe_open(str(base / "model.safetensors"), framework="pt") as base_weights:
        eos_keys = [key for key in weights.keys() if "trainable_tokens_delta" in key]
        require(eos_keys and all(weights.get_tensor(key).numel() == base_config["hidden_size"] for key in eos_keys),
                "Adapter must carry the trained EOS row")
        for key in weights.keys():
            if not key.endswith(".lora_A.weight"):
                continue
            name = key.removesuffix(".lora_A.weight").removeprefix("base_model.model.")
            match = re.fullmatch(r"model.layers\.(\d+)\.(self_attn|mlp)\.(\w+)", name)
            require(match and match[3] in TARGETS, f"Unexpected LoRA module: {name}")
            a = weights.get_tensor(key)
            b = weights.get_tensor(key.replace(".lora_A.", ".lora_B."))
            require(a.shape[0] == b.shape[1] == rank, f"Rank differs: {name}")
            left, singular, right = small_svd(a, b, scale)
            energy = singular.square()
            base_weight = base_weights.get_tensor(name + ".weight")
            require(tuple(base_weight.shape) == (b.shape[0], a.shape[1]), f"Base shape differs: {name}")
            base_norm = float(torch.linalg.vector_norm(base_weight.float()))
            norm = float(torch.linalg.vector_norm(singular))
            coordinates = []
            for i in range(rank):
                def strongest(vector):
                    return [{"index": int(j), "value": float(vector[j])}
                            for j in vector.abs().topk(min(5, vector.numel())).indices]
                coordinates.append({"direction": i, "sigma": float(singular[i]),
                                    "input_coordinates": strongest(right[i]),
                                    "output_coordinates": strongest(left[:, i])})
            modules[name] = {
                "layer": int(match[1]), "projection": match[3], "shape": list(base_weight.shape),
                "frobenius": norm, "base_frobenius": base_norm, "relative_frobenius": norm / base_norm,
                "energy_top1": float(energy[0] / energy.sum()) if norm else 0.0,
                "directions": coordinates,
            }
    expected = {(layer, name) for layer in range(base_config["num_hidden_layers"]) for name in TARGETS}
    require({(entry["layer"], entry["projection"]) for entry in modules.values()} == expected, "Incomplete LoRA inventory")
    for axis in ("layer", "projection"):
        summary = {}
        for entry in modules.values():
            bucket = summary.setdefault(str(entry[axis]), {"update_energy": 0.0, "base_energy": 0.0})
            bucket["update_energy"] += entry["frobenius"] ** 2
            bucket["base_energy"] += entry["base_frobenius"] ** 2
        write_json(output / (axis + "-energy.json"), {
            key: {**bucket, "relative_frobenius": (bucket["update_energy"] / bucket["base_energy"]) ** 0.5}
            for key, bucket in summary.items()
        })
    inventory = {"rank": rank, "scale": scale, "eos_adapter_keys": eos_keys,
                 "adapter_sha256": file_sha256(adapter / "adapter_model.safetensors"),
                 "modules": modules, "scope": "Singular energy measures weight change. Coordinates refer to each projection's input and output spaces."}
    write_json(output / "lora-inventory.json", inventory)


def load_model(folder, adapter=None, device="cuda"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from chat_contract import configure_tokenizer

    tokenizer = AutoTokenizer.from_pretrained(adapter or folder, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(folder, local_files_only=True, trust_remote_code=False,
        dtype=torch.bfloat16 if device == "cuda" else torch.float32, attn_implementation="sdpa")
    if device == "cpu":
        require(model.config.hidden_size <= 64 and model.config.num_hidden_layers <= 2, "CPU fixture only")
    configure_tokenizer(tokenizer, model)
    if adapter is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False, local_files_only=True)
    return tokenizer, model.to(device).eval()


def token_stats(logits, token):
    import torch
    logits = logits.float()
    value = logits[token]
    return {"id": int(token), "logit": float(value), "probability": float(torch.exp(value - logits.logsumexp(-1))),
            "rank": int((logits > value).sum()) + 1, "ties": int((logits == value).sum())}


def measure(model, tokenizer, row, score, cap=64, features=None, observation=None):
    import torch

    device = next(model.parameters()).device
    messages = row["messages"]
    prompt = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(messages + [{"role": "assistant", "content": row["answers"][0]}], tokenize=True)
    eos = tokenizer.eos_token_id
    require(full[:len(prompt)] == prompt and len(prompt) <= 1536 and eos in full[len(prompt):],
            f"Prompt or gold boundary differs: {row['id']}")
    end = full.index(eos, len(prompt))
    targets = full[len(prompt):end + 1]
    ids = torch.tensor([full[:end]], device=device)
    x = ids[:, :len(prompt)]
    with torch.inference_mode():
        with observation if observation is not None else nullcontext():
            gold = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False,
                         logits_to_keep=len(targets)).logits[0]
        require(gold.shape[0] == len(targets), "Teacher-forced logits and target sequence differ")
        gold_stats = [token_stats(logits, token) for logits, token in zip(gold, targets)]
        first_eos = token_stats(gold[0], eos)
        after_gold_eos = gold_stats[-1]
        feature_values = dict(features) if features is not None else {}
        del gold
        generated = model.generate(input_ids=x, attention_mask=torch.ones_like(x), do_sample=False,
            max_new_tokens=cap, min_new_tokens=0, eos_token_id=eos, pad_token_id=tokenizer.pad_token_id,
            forced_eos_token_id=None, return_dict_in_generate=True, output_scores=True, use_cache=True)
        tokens = generated.sequences[0, x.shape[1]:].tolist()
        trace = [{"eos": token_stats(logits[0], eos), "selected": token_stats(logits[0], token),
                  "top5": logits[0].topk(5).indices.tolist()}
                 for logits, token in zip(generated.scores, tokens)]
    text = tokenizer.decode(tokens, skip_special_tokens=True)
    scores = score.answer_scores(text, row["answers"])
    reason = "stop" if tokens and tokens[-1] == eos else "length"
    folded = score.normalize_answer(text)
    refs = [score.normalize_answer(a) for a in row["answers"]]
    if not text.strip():
        category = "empty"
    elif reason == "length":
        category = "token_limit"
    elif scores["em"]:
        category = "correct"
    elif folded and any(folded in answer for answer in refs):
        category = "shorter_answer_span"
    elif folded and any(answer and answer in folded for answer in refs):
        category = "extra_answer_text"
    else:
        category = "other_mismatch"
    return {"id": row["id"], "group_id": row["group_id"], "prompt_hash": row["prompt_hash"],
            "question": messages[-1]["content"].split("\n\n问题：")[-1],
            "answers": row["answers"], "output": text, "generated_tokens": tokens, "finish_reason": reason,
            **scores, "category": category, "first_eos": first_eos, "gold_eos": after_gold_eos,
            "teacher_forced": gold_stats, "generation": trace, "direction_features_at_gold_end": feature_values}


def record(folder, row, action, identity):
    path = folder / (hashlib.sha256(row["id"].encode()).hexdigest()[:24] + ".json")
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        require(saved["id"] == row["id"] and saved["prompt_hash"] == row["prompt_hash"]
                and saved["identity"] == identity, f"Existing prediction contract differs: {path}")
        return saved
    result = {**action(), "identity": identity}
    write_json(path, result)
    print(f"[{folder.name}] {row['id']} EM={result['em']:.0f} {result['category']}", flush=True)
    return result


def differences(base, changed):
    tokens, other = base["generated_tokens"], changed["generated_tokens"]
    first = next((i for i, (a, b) in enumerate(zip(tokens, other)) if a != b),
                 min(len(tokens), len(other)) if len(tokens) != len(other) else None)
    return {"id": base["id"], "group_id": base["group_id"], "baseline_category": base["category"],
            "em_delta": changed["em"] - base["em"], "f1_delta": changed["char_f1"] - base["char_f1"],
            "stop_delta": int(changed["finish_reason"] == "stop") - int(base["finish_reason"] == "stop"),
            "gold_eos_probability_delta": changed["gold_eos"]["probability"] - base["gold_eos"]["probability"],
            "gold_eos_rank_delta": changed["gold_eos"]["rank"] - base["gold_eos"]["rank"],
            "first_gold_token_rank_delta": changed["teacher_forced"][0]["rank"] - base["teacher_forced"][0]["rank"],
            "first_divergent_generated_index": first, "before": base["output"], "after": changed["output"]}


@contextmanager
def intervene(modules, selection):
    """Only touch LoRA B outputs; leave base, biases and the trained EOS row active."""
    import torch
    with ExitStack() as stack:
        for name, direction in selection:
            module = modules[name]
            target = module.lora_B[ADAPTER]
            if direction is None:
                hook = lambda _, inputs, output: torch.zeros_like(output)
            else:
                u, _, _ = small_svd(module.lora_A[ADAPTER].weight, target.weight, module.scaling[ADAPTER])
                indices = [direction] if isinstance(direction, int) else direction
                vectors = u[:, indices].to(device=target.weight.device, dtype=torch.float32)

                def hook(_, inputs, output, vectors=vectors):
                    values = output.float()
                    return (values - (values @ vectors) @ vectors.T).to(output.dtype)
            handle = target.register_forward_hook(hook)
            stack.callback(handle.remove)
        yield


@contextmanager
def observe_direction(module, direction, features):
    import torch
    a, b = module.lora_A[ADAPTER], module.lora_B[ADAPTER]
    u, s, vt = small_svd(a.weight, b.weight, module.scaling[ADAPTER])
    v = vt[direction].to(a.weight.device, torch.float32)
    u = u[:, direction].to(b.weight.device, torch.float32)
    sigma = float(s[direction])

    def input_hook(_, args):
        features["input_projection"] = float(args[0][0, -1].float() @ v)

    def output_hook(_, args, output):
        features["scaled_output_projection"] = float(output[0, -1].float() @ u) * module.scaling[ADAPTER]
        features["sigma"] = sigma

    with ExitStack() as stack:
        stack.callback(a.register_forward_pre_hook(input_hook).remove)
        stack.callback(b.register_forward_hook(output_hook).remove)
        yield


def aggregate(base, changed, score, bootstrap=False):
    rows = [differences(a, b) for a, b in zip(base, changed)]
    def stats(items):
        return {"n": len(items), "paragraphs": len({r["group_id"] for r in items}),
                "degraded": sum(r["em_delta"] < 0 for r in items), "improved": sum(r["em_delta"] > 0 for r in items),
                "unchanged_em": sum(r["em_delta"] == 0 for r in items),
                "changed_tokens": sum(r["first_divergent_generated_index"] is not None for r in items),
                "changed_eos_stop": sum(r["stop_delta"] != 0 for r in items),
                "em_delta_points": 100 * sum(r["em_delta"] for r in items) / len(items),
                "f1_delta_points": 100 * sum(r["f1_delta"] for r in items) / len(items),
                "mean_eos_probability_delta": sum(r["gold_eos_probability_delta"] for r in items) / len(items),
                "em_delta_ci95": score.bootstrap(items, "em_delta", repetitions=2000)
                if bootstrap and len({r["group_id"] for r in items}) >= 2 else None}
    groups = {name: stats([r for r in rows if r["baseline_category"] == name])
              for name in sorted({r["baseline_category"] for r in rows})}
    return {"overall": stats(rows), "by_baseline_category": groups, "cases": rows}


def partition(rows, baseline, historical):
    def order(row):
        return digest(["sft-lora-study-v1", row["group_id"]])
    # A historical regression group goes in neither screening nor confirmation.
    historical_groups = {r["group_id"] for r in rows if r["id"] in historical}
    groups = sorted({r["group_id"] for r in rows if r["group_id"] not in historical_groups},
                    key=lambda key: digest(["sft-lora-study-v1", key]))
    screen_groups = set(groups[::3])
    discoveries, confirmations, regressions = [], [], []
    for row in sorted(rows, key=lambda row: (order(row), row["id"])):
        if row["id"] in historical:
            regressions.append(row)
        elif row["group_id"] in historical_groups:
            continue
        elif row["group_id"] in screen_groups:
            discoveries.append(row)
        else:
            confirmations.append(row)
    def balanced(pool, cap):
        good = [r for r in pool if baseline[r["id"]]["em"] == 1]
        bad = [r for r in pool if baseline[r["id"]]["em"] == 0]
        selected = bad[:cap // 2] + good[:cap // 2]
        selected_ids = {r["id"] for r in selected}
        return (selected + [r for r in pool if r["id"] not in selected_ids])[:cap]
    return balanced(discoveries, 12), balanced(confirmations, 48), regressions


def study(args):
    import torch

    torch.set_num_threads(2)
    score = scorer()
    rows = read_jsonl(args.data, "eval")
    output = args.output
    if args.action == "inventory":
        inspect_adapter(args.adapter, args.base, output)
        return
    weight_source = args.merged if args.action == "evaluate" else args.base
    adapter_files = None
    if args.action == "intervene":
        adapter_files = model_files_fingerprint(args.adapter)
        adapter_files["adapter_config.json"] = file_sha256(args.adapter / "adapter_config.json")
    model_files = model_files_fingerprint(weight_source)
    adapter_export = args.adapter / "export.json"
    if args.action == "intervene" and adapter_export.is_file():
        export_identity = json.loads(adapter_export.read_text(encoding="utf-8"))
        require(export_identity["base_weights_sha256"] == model_files["model.safetensors"]
                and export_identity["checkpoint_adapter_sha256"] == adapter_files["adapter_model.safetensors"],
                "Selected base and adapter must match the signed-off export")
    from importlib.metadata import version
    identity = digest({"data": file_sha256(args.data), "code": file_sha256(__file__),
                       "template": file_sha256(ROOT / "templates/qwen_chat.jinja"),
                       "scorer": file_sha256(ROOT / "scripts/06_eval_mini.py"),
                       "model": model_files, "adapter": adapter_files,
                       "history": file_sha256(args.history),
                       "device": args.device, "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
                       "versions": {pkg: version(pkg) for pkg in ("torch", "transformers", "peft", "tokenizers")},
                       "cap": args.cap})
    if args.action == "evaluate":
        tokenizer, model = load_model(args.merged, device=args.device)
        results = [record(output / "merged-cases", row, lambda: measure(model, tokenizer, row, score, args.cap), identity)
                   for row in rows]
        summary = {"n": len(results), "em_percent": 100 * sum(item["em"] for item in results) / len(results),
                   "char_f1_percent": 100 * sum(item["char_f1"] for item in results) / len(results),
                   "finish_reasons": dict(Counter(item["finish_reason"] for item in results)),
                   "categories": dict(Counter(item["category"] for item in results))}
        write_json(output / "evaluation.json", summary)
        rows_by_id = {row["id"]: row for row in rows}
        write_json(output / "example-errors.json", [
            {**r, "messages": rows_by_id[r["id"]]["messages"]} for r in results if not r["em"]])
        dialogue_contract = ROOT / "configs/sft_study_dialogues.json"
        dialogue_identity = digest([identity, file_sha256(dialogue_contract)])
        dialogues = []
        for sample in json.loads(dialogue_contract.read_text(encoding="utf-8")):
            row = {**sample, "group_id": sample["id"], "prompt_hash": digest(sample["messages"])}
            dialogues.append({**record(output / "dialogue", row,
                lambda: measure(model, tokenizer, row, score, args.cap), dialogue_identity),
                "messages": row["messages"]})
        write_json(output / "dialogue-summary.json", {
            "n": len(dialogues), "exact_and_natural_stop": sum(row["em"] == 1 and row["finish_reason"] == "stop"
                for row in dialogues), "cases": dialogues, "scope": "Hand-authored formatting and short-answer dialogue examples"})
        return

    inventory = json.loads((output / "lora-inventory.json").read_text(encoding="utf-8"))
    require(inventory["adapter_sha256"] == file_sha256(args.adapter / "adapter_model.safetensors"), "SVD model differs")
    baseline = {r["id"]: r for path in (output / "merged-cases").glob("*.json")
                for r in [json.loads(path.read_text(encoding="utf-8"))]}
    require(set(baseline) == {r["id"] for r in rows}
            and all(baseline[r["id"]]["prompt_hash"] == r["prompt_hash"] for r in rows), "Merged evaluation incomplete")
    history = json.loads(args.history.read_text(encoding="utf-8"))
    discovery, confirmation, regression = partition(rows, baseline, {row["id"] for row in history["cases"]})
    require(discovery and confirmation, "Need two paragraph groups for direction study")
    write_json(output / "study-split.json", {"discovery": [r["id"] for r in discovery],
                                            "confirmation": [r["id"] for r in confirmation],
                                            "historical_regression": [r["id"] for r in regression]})
    tokenizer, model = load_model(args.base, args.adapter, args.device)
    modules = {name: model.get_base_model().get_submodule(name) for name in inventory["modules"]}
    require(all(module.active_adapters == [ADAPTER] and not module.merged for module in modules.values()),
            "Expected the unmerged active SFT LoRA")
    cases = discovery + confirmation + regression
    live = {r["id"]: record(output / "adapter-baseline", r,
            lambda: measure(model, tokenizer, r, score, args.cap), identity) for r in cases}
    write_json(output / "adapter-vs-merged.json", aggregate(
        [baseline[r["id"]] for r in cases], [live[r["id"]] for r in cases], score))
    # Sham runs the same forward path twice; a discrepancy invalidates causal interpretations.
    sham = record(output / "sham", discovery[0], lambda: measure(model, tokenizer, discovery[0], score, args.cap), identity)
    original = live[sham["id"]]
    require(sham["generated_tokens"] == original["generated_tokens"]
            and abs(sham["gold_eos"]["probability"] - original["gold_eos"]["probability"]) < 1e-5,
            "Unmodified adapter replay differs; inspect generation determinism")
    conditions = {}
    for layer in sorted({v["layer"] for v in inventory["modules"].values()}):
        conditions[f"layer-{layer:02d}"] = [(name, None) for name, v in inventory["modules"].items() if v["layer"] == layer]
    for projection in sorted(TARGETS):
        conditions["family-" + projection] = [(name, None) for name in modules if name.endswith("." + projection)]
    largest = sorted(modules, key=lambda key: (-inventory["modules"][key]["relative_frobenius"], key))[:6]
    for name in largest:
        conditions["module-" + name] = [(name, None)]
        values = [d["sigma"] for d in inventory["modules"][name]["directions"]]
        start = 0
        while start < min(2, len(values)) and values[start] > 0:
            end = start + 1
            while end < len(values) and values[start] - values[end] <= values[start] * 1e-3:
                end += 1
            # Near-equal singular values define a subspace more reliably than a single vector.
            suffix = str(start) if end == start + 1 else f"{start}-through-{end - 1}"
            conditions[f"svd-{name}-{suffix}"] = [(name, list(range(start, end)))]
            start = end
    conditions["all-lora-off"] = [(name, None) for name in modules]
    conditions["base-adapter-off"] = []
    screen_results = {}
    for label, selection in conditions.items():
        context = model.disable_adapter() if label == "base-adapter-off" else intervene(modules, selection)
        with context:
            changed = [record(output / "screen" / label, row, lambda: measure(model, tokenizer, row, score, args.cap),
                              digest([identity, label, selection])) for row in discovery]
        screen_results[label] = aggregate([live[r["id"]] for r in discovery], changed, score)
        write_json(output / "screen-summary.json", screen_results)
    candidates = ["all-lora-off", "base-adapter-off"]
    for prefix in ("layer-", "family-", "module-", "svd-"):
        pool = [label for label in conditions if label.startswith(prefix)]
        ranked = sorted(pool, key=lambda label: (
            -sum(abs(r["f1_delta"]) for r in screen_results[label]["cases"]),
            -screen_results[label]["overall"]["changed_tokens"], label))
        candidates.extend(ranked[:1])
    write_json(output / "confirmation-plan.json", {"conditions": candidates, "screen_rule": "Largest sum of absolute paired F1 changes, then token changes, then label."})
    final = {}
    for label in candidates:
        selection = conditions[label]
        if label.startswith("svd-"):
            name, directions = selection[0]
            for direction in directions:
                for row in confirmation + regression:
                    features = {}
                    record(output / "features" / f"{label}-vector-{direction}", row,
                           lambda: measure(model, tokenizer, row, score, args.cap, features,
                                           observe_direction(modules[name], direction, features)),
                           digest([identity, "features", name, direction]))
        for split, pool in (("confirmation", confirmation), ("historical", regression)):
            if not pool:
                continue
            context = model.disable_adapter() if label == "base-adapter-off" else intervene(modules, selection)
            with context:
                changed = [record(output / split / label, row, lambda: measure(model, tokenizer, row, score, args.cap),
                                  digest([identity, label, selection])) for row in pool]
            final.setdefault(label, {})[split] = aggregate([live[r["id"]] for r in pool], changed, score,
                                                           bootstrap=split == "confirmation")
            write_json(output / "intervention-summary.json", final)
    eos = {}
    for split, pool in (("confirmation", confirmation), ("historical", regression)):
        if not pool:
            continue
        def group(label):
            return [json.loads((output / split / label / (hashlib.sha256(row["id"].encode()).hexdigest()[:24] + ".json"))
                               .read_text(encoding="utf-8")) for row in pool]
        eos[split] = aggregate(group("base-adapter-off"), group("all-lora-off"), score, bootstrap=split == "confirmation")
    write_json(output / "eos-only-contrast.json", eos)
    evaluation = json.loads((output / "evaluation.json").read_text(encoding="utf-8"))
    report = [
        "# SFT 样例与 LoRA 干预",
        "",
        f"验证集 {evaluation['n']} 题，EM {evaluation['em_percent']:.2f}%，字符 F1 {evaluation['char_f1_percent']:.2f}%。",
        f"自然停止 {evaluation['finish_reasons'].get('stop', 0)} 题。典型错误和原始生成轨迹见 example-errors.json。",
        "",
        f"筛选 {len(discovery)} 题，复核 {len(confirmation)} 题，旧实验差异回归 {len(regression)} 题。",
        "复核按段落与筛选隔离，来源仍是已使用的验证集。下表区间仅作描述，未校正多组比较。",
        "",
        "| 屏蔽项 | 基线题型 | 题数 | 变差 | 改善 | EM 不变 | EOS 概率变化均值 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for label, splits in final.items():
        for category, stats in splits["confirmation"]["by_baseline_category"].items():
            report.append(f"| {label} | {category} | {stats['n']} | {stats['degraded']} | "
                          f"{stats['improved']} | {stats['unchanged_em']} | {stats['mean_eos_probability_delta']:+.4f} |")
    report += ["", "逐题变化及改善、不变的反例见 intervention-summary.json。"
               "features 记录选定方向在标准答案末尾的投影，方向坐标是对应模块的维度。",
               "", "权重变化最大的模块及其全部奇异值见 lora-inventory.json。"
               "哪些题受影响以配对屏蔽后的生成记录为准。"]
    partial = output / "REPORT.md.tmp"
    partial.write_text("\n".join(report) + "\n", encoding="utf-8")
    partial.replace(output / "REPORT.md")
    write_json(output / "study-complete.json", {
        "screen_conditions": len(conditions), "confirmed_conditions": candidates,
        "discovery_n": len(discovery), "confirmation_n": len(confirmation), "historical_n": len(regression),
        "scope": "Paired inference interventions on this adapter and selected inputs. Confirmation is a paragraph-disjoint subset of prior validation, stratified on model outcome, and not an independent external test. Intervals are descriptive and unadjusted.",
        "interpretation": "Read each category's deterioration, improvement, unchanged counts and counterexamples. Large singular values and input coordinates alone do not assign a semantic function."
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["inventory", "evaluate", "intervene"])
    for name in ["base", "adapter", "merged", "data", "output", "history"]:
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--cap", type=int, default=64)
    study(parser.parse_args())


if __name__ == "__main__":
    main()
