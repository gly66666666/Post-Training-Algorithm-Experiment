"""Test-only CPU LM-head reference for TRL 1.15 builds without Triton.

Production entry points are not patched. Only the fused projection/log-softmax
is replaced with differentiable torch operations for tiny recovery tests.
"""
import runpy
import sys

import torch
import torch.nn.functional as F
import trl.trainer.utils as utils


if utils._ChunkedLogProbFunction is None:
    class TorchReferenceLogProb:
        @staticmethod
        def apply(hidden, weight, bias, labels, temperature, chunk_size, softcap, scale, outputs):
            logits = F.linear(hidden, weight, bias) * scale
            if softcap is not None:
                logits = softcap * torch.tanh(logits / softcap)
            logits = logits.float() / temperature
            log_probs = logits.log_softmax(dim=-1)
            values = {"log_probs": log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1),
                      "entropy": -(log_probs.exp() * log_probs).sum(-1),
                      "log_sum_sq_probs": (2 * log_probs).logsumexp(-1),
                      "mean_logits": logits.mean(-1), "is_top1": logits.argmax(-1).eq(labels)}
            return tuple(values[key] if key in outputs else None for key in
                         ("log_probs", "entropy", "log_sum_sq_probs", "mean_logits", "is_top1"))

    utils._ChunkedLogProbFunction = TorchReferenceLogProb

entry = sys.argv.pop(1)
sys.path.insert(0, str(__import__("pathlib").Path(entry).parent))
sys.argv[0] = entry
runpy.run_path(entry, run_name="__main__")
