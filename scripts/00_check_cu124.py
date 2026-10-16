#!/usr/bin/env python
"""Check the isolated CUDA 12.4 dependency profile; optionally exercise the GPU."""
import argparse
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-cuda", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    expected = {}
    for raw in (root / "requirements.train.cu124.txt").read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if line:
            name, wanted = line.split("==", 1)
            expected[name] = wanted
    installed, errors = {}, []
    if sys.version_info[:2] not in {(3, 11), (3, 12)}:
        errors.append("Use Python 3.11 or 3.12 for this profile")
    for name, wanted in expected.items():
        try:
            installed[name] = version(name)
        except PackageNotFoundError:
            errors.append(f"Missing dependency: {name}")
            continue
        if installed[name].split("+", 1)[0] != wanted:
            errors.append(f"{name}: expected {wanted}, found {installed[name]}")
    report = {"python": sys.version.split()[0], "executable": sys.executable,
              "versions": installed, "require_cuda": args.require_cuda}
    if not errors:
        try:
            import torch
            from trl import DPOTrainer, SFTTrainer  # noqa: F401
            from transformers import Qwen2ForCausalLM  # noqa: F401

            report.update(cuda_available=torch.cuda.is_available(), cuda_runtime=torch.version.cuda)
            if args.require_cuda:
                if not torch.cuda.is_available() or torch.version.cuda != "12.4":
                    errors.append("Expected a working CUDA 12.4 PyTorch build; install torch from the cu124 index")
                else:
                    properties = torch.cuda.get_device_properties(0)
                    report.update(gpu=properties.name, memory_gib=round(properties.total_memory / 2**30, 2))
                    a = torch.randn(32, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
                    b = torch.randn(32, 32, device="cuda", dtype=torch.bfloat16)
                    (a @ b).float().square().mean().backward()
                    torch.cuda.synchronize()
                    if not bool(torch.isfinite(a.grad).all()):
                        errors.append("GPU BF16 backward produced a non-finite gradient")
                    report["bf16_backward"] = "passed" if not errors else "failed"
        except Exception as exc:
            errors.append(f"Import/GPU check failed: {type(exc).__name__}: {exc}")
    report.update(ok=not errors, errors=errors,
                  scope="dependency/import check and optional tiny BF16 GPU backward; full training still needs acceptance")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
