"""公共工具：配置加载、随机种子、dtype 兼容、LoRA 构造、环境快照。

兼容默认训练环境及 requirements.train.cu124.txt 的独立环境。
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import torch
import yaml


def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        text=f.read()
    try:return json.loads(text) or {}
    except json.JSONDecodeError:return yaml.safe_load(text) or {}


def set_seed(seed: int) -> None:
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def from_pretrained_dtype_kwargs(model_cls, dtype: str = "bfloat16") -> dict:
    """transformers 4.56 用 torch_dtype，5.x 改成了 dtype。探测签名，两种都兼容。"""
    import inspect
    from transformers import __version__ as transformers_version

    d = getattr(torch, dtype) if isinstance(dtype, str) else dtype
    params = inspect.signature(model_cls.from_pretrained).parameters
    key = "dtype" if int(transformers_version.split(".")[0]) >= 5 or "dtype" in params else "torch_dtype"
    return {key: d}


def build_lora_config(peft_sec: dict | None):
    """peft_sec 为 None 时返回 None（全参微调）。"""
    if not peft_sec:
        return None
    from peft import LoraConfig

    supported = {"r", "lora_alpha", "lora_dropout", "bias", "target_modules",
                 "trainable_token_indices", "modules_to_save"}
    unknown = set(peft_sec) - supported
    if unknown:
        raise ValueError(f"Unsupported PEFT configuration fields: {sorted(unknown)}")
    extra = {key: peft_sec[key] for key in ("trainable_token_indices", "modules_to_save") if key in peft_sec}
    if "trainable_token_indices" in extra:
        indices = extra["trainable_token_indices"]
        if not isinstance(indices, list) or not indices or any(type(i) is not int or i < 0 for i in indices):
            raise ValueError("trainable_token_indices must be a nonempty list of nonnegative token IDs")
        if len(indices) != len(set(indices)):
            raise ValueError("Duplicate trainable token IDs")

    return LoraConfig(
        r=peft_sec.get("r", 16),
        lora_alpha=peft_sec.get("lora_alpha", 32),
        lora_dropout=peft_sec.get("lora_dropout", 0.05),
        bias=peft_sec.get("bias", "none"),
        task_type="CAUSAL_LM",
        target_modules=peft_sec.get(
            "target_modules",
            ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
        **extra,
    )


def filter_known_fields(cfg_cls, section: dict, where: str) -> dict:
    """保留 dataclass 字段及由兼容层处理的字段，告警过滤其余配置键。"""
    if not section:
        return {}
    valid = set(cfg_cls.__dataclass_fields__.keys())
    handled = {"warmup_ratio"}  # 必须留给后续 resolve_warmup，不能提前过滤
    unknown = [k for k in section if k not in valid and k not in handled]
    if unknown:
        raise ValueError(f"{where}: unsupported configuration fields: {unknown}; run 00_lint_config.py")
    return {k: v for k, v in section.items() if k in valid or k in handled}


def resolve_warmup(cfg_cls, kwargs: dict, n_samples: int | None = None) -> dict:
    """transformers v5 删掉了 warmup_ratio（只剩 warmup_steps / lr_scheduler_kwargs）。

    为了 yaml 仍然可读性优先，这里允许写 warmup_ratio，由本函数换算成 warmup_steps。
    如果当前版本本来就支持 warmup_ratio，则原样返回。
    """
    import math

    fields = set(cfg_cls.__dataclass_fields__.keys())
    ratio = kwargs.get("warmup_ratio")
    if ratio is None:
        return kwargs
    if "warmup_ratio" in fields:
        return kwargs  # 老版本直接支持

    kwargs.pop("warmup_ratio", None)
    if kwargs.get("warmup_steps"):
        return kwargs
    if not n_samples:
        print("[warn] 当前 transformers 不支持 warmup_ratio，且无法推断总步数，已忽略热身")
        return kwargs

    bs = int(kwargs.get("per_device_train_batch_size", 1))
    ga = int(kwargs.get("gradient_accumulation_steps", 1))
    epochs = float(kwargs.get("num_train_epochs", 1))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size != 1:
        raise ValueError("These training entries currently support one process/GPU only")
    steps = int(kwargs.get("max_steps", -1))
    total_steps = steps if steps > 0 else max(1, math.ceil(n_samples / max(1, bs * ga)) * epochs)
    kwargs["warmup_steps"] = max(0, int(math.ceil(total_steps * float(ratio))))
    print(f"[info] transformers v5 无 warmup_ratio -> 换算为 warmup_steps={kwargs['warmup_steps']}")
    return kwargs


def git_commit() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL)
            .decode()
            .strip()
        )
    except Exception:
        return "unknown"


def env_snapshot(out_dir: str) -> dict:
    import transformers

    try:
        import trl
        trl_v = trl.__version__
    except Exception:
        trl_v = "unknown"
    try:
        import peft

        peft_v = peft.__version__
    except Exception:
        peft_v = "unknown"

    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
        "transformers": transformers.__version__,
        "trl": trl_v,
        "peft": peft_v,
        "git_commit": git_commit(),
        "hf_endpoint": os.environ.get("HF_ENDPOINT", ""),
    }
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(out_dir) / "env.json", "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    print("[env] " + json.dumps(info, ensure_ascii=False))
    return info


def load_jsonl(path: str, max_samples: int | None = None, seed: int = 42):
    import random

    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if max_samples is not None and max_samples < len(rows):
        random.Random(seed).shuffle(rows)
        rows = rows[:max_samples]
    return rows


def save_jsonl(rows, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
