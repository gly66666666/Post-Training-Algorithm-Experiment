#!/usr/bin/env python
"""离线接口校验：**不需要 GPU，也不需要下载模型权重**。

上云之前先跑这个，能提前暴露绝大部分 API 不兼容问题：

    python scripts/00_lint_config.py

它做四件事：
1. 打印 torch / transformers / trl / peft 版本；
2. 用真实的 SFTConfig / DPOConfig dataclass 校验 configs/*.yaml 里的每个字段
   （版本升级后出现改名/删字段时，这里会立刻报出来）；
3. 校验 SFTTrainer / DPOTrainer 的构造参数名；
4. 检查 tokenizer.apply_chat_template 是否支持 return_assistant_tokens_mask
   （01_sft.py 的 mask 自检依赖它）。
"""
from __future__ import annotations

import glob
import argparse
import inspect
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
import transformers
from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

from common import load_yaml, resolve_warmup

try:
    import trl

    TRL_V = trl.__version__
except Exception:
    TRL_V = "?"
import peft

OK = "  [ok]"
BAD = "  [FAIL]"


HANDLED = {"warmup_ratio"}  # 由 common.resolve_warmup 换算成 warmup_steps


def lint_section(cfg_cls, section: dict, where: str) -> list[str]:
    """返回既不被当前版本识别、也没有兼容层的字段。"""
    if not section:
        return []
    valid = set(cfg_cls.__dataclass_fields__.keys())
    return [k for k in section if k not in valid and k not in HANDLED]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", action="append", help="Check a specific YAML; repeat for multiple files")
    options = parser.parse_args()
    print("=" * 60)
    print("版本")
    print("=" * 60)
    print(f"  torch        {torch.__version__}  (cuda available: {torch.cuda.is_available()})")
    print(f"  transformers {transformers.__version__}")
    print(f"  trl          {TRL_V}")
    print(f"  peft         {peft.__version__}")

    fail = 0

    print()
    print("=" * 60)
    print("1) Trainer 构造参数名")
    print("=" * 60)
    for cls, need in [
        (SFTTrainer, ["model", "args", "train_dataset", "peft_config", "processing_class"]),
        (DPOTrainer, ["model", "ref_model", "args", "train_dataset", "peft_config", "processing_class"]),
    ]:
        params = set(inspect.signature(cls.__init__).parameters.keys())
        missing = [n for n in need if n not in params]
        print(f"  {cls.__name__}: {'缺少 ' + str(missing) if missing else '所需参数齐全'}")
        if missing:
            fail += 1

    print()
    print("=" * 60)
    print("2) configs/*.yaml 字段校验")
    print("=" * 60)
    files = options.config or sorted(glob.glob("configs/*.yaml"))
    if not files:
        print("  没找到 configs/*.yaml（请在本仓库根目录运行）")
        fail += 1
    for path in files:
        cfg = load_yaml(path)
        is_dpo = "dpo" in cfg
        cls = DPOConfig if is_dpo else SFTConfig
        section = {**(cfg.get("dpo") or {}), **(cfg.get("sft") or {}), **(cfg.get("train") or {})}
        unknown = lint_section(cls, section, path)
        translated = [k for k in section if k in HANDLED and k not in cls.__dataclass_fields__]
        status = OK if not unknown else BAD
        if unknown:
            fail += 1
        print(f"{status} {path}  ({cls.__name__}, {len(section)} 个字段)")
        if translated:
            print(f"       [compat] {translated} 当前版本不直接支持，已由 resolve_warmup 换算")
        if unknown:
            print(f"       不认识的字段：{unknown}")

        # 真正实例化一次，触发 dataclass 的 __post_init__ 校验
        try:
            if is_dpo:
                from dpo_compat import validate_dpo_loss
                validate_dpo_loss(section)
            kw = {k: v for k, v in section.items() if k in cls.__dataclass_fields__ or k in HANDLED}
            kw = resolve_warmup(cls, kw, n_samples=1000)   # v5 起要把 ratio 换成 steps
            if not torch.cuda.is_available():
                kw["bf16"] = False
                kw["fp16"] = False
                kw["use_cpu"] = True                        # 本机无 GPU 时的降级，云上不会走到
            obj = cls(output_dir="/tmp/_lint", **kw)
            if is_dpo:
                print(f"       beta={obj.beta} loss_type={obj.loss_type} "
                      f"loss_weights={obj.loss_weights} max_length={obj.max_length} "
                      f"truncation_mode={obj.truncation_mode}")
            else:
                print(f"       max_length={obj.max_length} packing={obj.packing} "
                      f"assistant_only_loss={obj.assistant_only_loss}")
        except Exception as e:
            fail += 1
            print(f"  [FAIL] 实例化失败：{type(e).__name__}: {e}")

    print()
    print("=" * 60)
    print("3) apply_chat_template 是否支持 return_assistant_tokens_mask")
    print("=" * 60)
    params = inspect.signature(transformers.PreTrainedTokenizerBase.apply_chat_template).parameters
    has = "return_assistant_tokens_mask" in params
    print(f"{OK if has else BAD} 支持：{has}")
    if not has:
        print("       严格 mask 校验需要此接口；请修复版本后再训练")
        fail += 1

    print()
    print("=" * 60)
    print("4) LoRA target_modules 与 peft 的兼容性（只做类型校验）")
    print("=" * 60)
    try:
        from common import build_lora_config

        cfg = build_lora_config({"r": 16, "lora_alpha": 32, "lora_dropout": 0.05})
        print(f"{OK} LoraConfig(r={cfg.r}, alpha={cfg.lora_alpha}, "
              f"target_modules={len(cfg.target_modules)} 个)")
    except Exception as e:
        fail += 1
        print(f"{BAD} {type(e).__name__}: {e}")

    print()
    print("=" * 60)
    print("结论：" + ("接口通过；仍需 tokenizer 模板检查和真实训练验收" if fail == 0 else f"发现 {fail} 处问题，先修再上云"))
    print("=" * 60)
    return 1 if fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
