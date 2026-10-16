"""Opt-in observations around public Trainer hooks; original training files stay intact."""
from datetime import datetime,timezone
from importlib.metadata import PackageNotFoundError,version
import os
import json
from pathlib import Path
import platform
import subprocess
import time
import uuid

from data_contracts import ROOT,file_sha256
from training_runtime import write_json


def utc():return datetime.now(timezone.utc).isoformat(timespec='seconds')


def provenance():
    try:commit=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],stderr=subprocess.DEVNULL,text=True,timeout=5).strip()
    except (OSError,subprocess.SubprocessError):commit='unknown; use source_sha256'
    packages={}
    for name in ('torch','transformers','trl','peft','datasets','accelerate','numpy'):
        try:packages[name]=version(name)
        except PackageNotFoundError:packages[name]='unavailable'
    try:
        driver=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader'],text=True,stderr=subprocess.DEVNULL,timeout=10).strip()
    except (OSError,subprocess.SubprocessError):driver=None
    bundle=ROOT/'SOURCE_BUNDLE_MANIFEST.json'
    bundle_commit=json.loads(bundle.read_text(encoding='utf-8')).get('source_commit') if bundle.exists() else None
    return {'git_commit':commit,'source_bundle_commit':bundle_commit,'python':platform.python_version(),'platform':platform.platform(),'cpu_logical_count':os.cpu_count(),
        'gpu_inventory':driver,'packages':packages,'source_sha256':{p.relative_to(ROOT).as_posix():file_sha256(p) for p in sorted((ROOT/'scripts').glob('*.py'))}}


def batch_observation(inputs):
    """Count actual collated rows and non-padding tokens, with objective-specific names."""
    first=next((inputs[k] for k in ('input_ids','chosen_input_ids','prompt_input_ids') if k in inputs),None)
    rows=int(first.shape[0]) if first is not None and hasattr(first,'shape') else None
    counts={}
    for key in ('attention_mask','prompt_attention_mask','chosen_attention_mask','rejected_attention_mask'):
        if key in inputs:counts[key+'_nonpad_tokens']=int(inputs[key].detach().sum().cpu())
    if 'labels' in inputs:counts['sft_supervised_tokens']=int(inputs['labels'].detach().ne(-100).sum().cpu())
    return rows,counts


def observed_trainer(base):
    from transformers import TrainerCallback
    import torch

    class ObservedTrainer(base):
        def training_step(self,model,inputs,*args,**kwargs):
            rows,tokens=batch_observation(inputs)
            loss=super().training_step(model,inputs,*args,**kwargs)
            self._observed['successful_microbatches']+=1
            if rows is None:self._observed['unidentified_batch_sizes']+=1
            else:self._observed['processed_examples']+=rows
            for key,value in tokens.items():self._observed['tokens'][key]=self._observed['tokens'].get(key,0)+value
            self._observed['returned_training_step_loss_sum']+=float(loss.detach().cpu())
            return loss

        def train(self,*args,**kwargs):
            record={'status':'running','started_utc':utc(),'restored_start_global_step':None,
                'successful_microbatches':0,'processed_examples':0,'unidentified_batch_sizes':0,'tokens':{},
                'returned_training_step_loss_sum':0.0,'scope':'Rows/tokens counted from successful training_step inputs; no eval rows. Returned step loss depends on the pinned Trainer accumulation convention.'}
            self._observed=record
            class Start(TrainerCallback):
                def on_train_begin(callback,args,state,control,**kw):record['restored_start_global_step']=state.global_step
            callback=Start();self.add_callback(callback)
            if torch.cuda.is_available():torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
            started=time.perf_counter()
            try:
                result=super().train(*args,**kwargs);record['framework_metrics']=result.metrics;record['status']='complete';return result
            except BaseException as exc:
                record['status']='failed';record['error_type']=type(exc).__name__;raise
            finally:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                    record['pytorch_peak_allocated_bytes']=torch.cuda.max_memory_allocated()
                    record['pytorch_peak_reserved_bytes']=torch.cuda.max_memory_reserved()
                record['trainer_call_seconds']=time.perf_counter()-started
                record['finished_utc']=utc();record['final_global_step']=self.state.global_step
                begin=record['restored_start_global_step']
                record['executed_optimizer_steps']=None if begin is None else self.state.global_step-begin
                steps=record['executed_optimizer_steps']
                record['returned_loss_per_executed_step']=record['returned_training_step_loss_sum']/steps if steps and record['status']=='complete' else None
                record['processed_examples_per_trainer_second']=record['processed_examples']/record['trainer_call_seconds']
                name=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'-'+uuid.uuid4().hex[:8]+'.json'
                write_json(Path(self.args.output_dir)/'telemetry'/name,record)
                self.remove_callback(callback)
    return ObservedTrainer
