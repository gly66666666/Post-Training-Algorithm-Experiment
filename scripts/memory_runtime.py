"""Single-batch training and one bounded CUDA OOM recovery without changing the objective."""
from contextlib import contextmanager
import json
import os
from pathlib import Path

from data_contracts import require
from training_runtime import write_json

OFFLOAD_ENV = 'POSTTRAIN_ACTIVATION_CPU_OFFLOAD'


def configure_batches(cfg, profile, stage, micro=False):
    if not profile:
        return cfg
    key = 'micro' if micro else stage
    previous = cfg['train']['per_device_train_batch_size']*cfg['train']['gradient_accumulation_steps']
    target = profile[key]
    batch,accumulation = target['batch_size'],target['gradient_accumulation_steps']
    require(type(batch) is int and batch>=1 and type(accumulation) is int and accumulation>=1,'Invalid low-memory batch policy')
    require(batch*accumulation==previous,'Low-memory profile changed the effective batch size')
    cfg['train'].update(per_device_train_batch_size=batch,gradient_accumulation_steps=accumulation,
                        per_device_eval_batch_size=1,gradient_checkpointing=True)
    if stage=='dpo':
        cfg['dpo']['precompute_ref_batch_size']=1
    return cfg


def cuda_oom(exc):
    return type(exc).__name__=='OutOfMemoryError' or 'cuda out of memory' in str(exc).lower()


def read_telemetry(path):
    try:
        return Path(path).read_bytes()
    except FileNotFoundError:
        return None


def fresh_cuda_oom(path, before, exc):
    if cuda_oom(exc):
        return True
    after = read_telemetry(path)
    if not after or after==before:
        return False
    try:value = json.loads(after)
    except ValueError:return False
    return value.get('cuda_oom',False) or value.get('error_type')=='OutOfMemoryError'


def train_with_memory_recovery(action, output, telemetry, environment, profile=None):
    if not profile or not profile.get('cpu_activation_offload_on_oom'):
        return action()
    marker = Path(output)/'memory-recovery.json'
    prior = json.loads(marker.read_text()) if marker.exists() else {}
    offloaded = prior.get('activation_cpu_offload',False) or environment.get(OFFLOAD_ENV)=='1'
    original = environment.get(OFFLOAD_ENV)
    try:
        if offloaded:
            environment[OFFLOAD_ENV]='1'
        before = read_telemetry(telemetry)
        try:
            return action()
        except Exception as exc:
            if offloaded or not fresh_cuda_oom(telemetry,before,exc):
                raise
            # The failed child has exited, releasing its CUDA allocations. A fresh process
            # resumes the latest complete checkpoint under the unchanged run manifest.
            write_json(marker,{'activation_cpu_offload':True,'reason':'confirmed_cuda_oom',
                'automatic_retries':1,'batch_size_changed_during_resume':False,
                'data_or_max_length_changed':False,'checkpoint_contract_relaxed':False})
            environment[OFFLOAD_ENV]='1'
            print('[memory-retry] CUDA OOM at batch=1; retrying once with CPU activation offload and the same checkpoint contract',flush=True)
            return action()
    finally:
        if original is None:environment.pop(OFFLOAD_ENV,None)
        else:environment[OFFLOAD_ENV]=original


@contextmanager
def activation_memory(output):
    enabled = os.environ.get(OFFLOAD_ENV)=='1'
    write_json(Path(output)/'activation-memory.json',{'activation_cpu_offload':enabled,
        'backend':'torch.autograd.graph.save_on_cpu' if enabled else 'standard',
        'objective_and_checkpoint_contract_unchanged':True})
    if enabled:
        import torch
        with torch.autograd.graph.save_on_cpu(pin_memory=torch.cuda.is_available()):
            yield
    else:
        yield
