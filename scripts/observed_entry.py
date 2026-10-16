#!/usr/bin/env python
"""Observe existing generation/training entry points without changing their contracts."""
import argparse
from datetime import datetime,timezone
import importlib.util
import json
from pathlib import Path
import sys
import time
import uuid

from data_contracts import ROOT
from experiment_telemetry import observed_trainer,provenance,utc
from training_runtime import write_json


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode',choices=['eval','train','candidates']);ap.add_argument('--stage',choices=['sft','dpo'],default='dpo')
    ap.add_argument('--telemetry',type=Path,required=True)
    raw=sys.argv[1:]
    if '--' not in raw:ap.error('Separate production entry arguments with --')
    boundary=raw.index('--');args=ap.parse_args(raw[:boundary]);arguments=raw[boundary+1:]
    name='06_eval_mini.py' if args.mode=='eval' else 'build_preference_candidates.py' if args.mode=='candidates' else '01_sft.py' if args.stage=='sft' else '05_dpo.py'
    import torch
    record={'status':'running','started_utc':utc(),'entry':name,'provenance':provenance(),
        'scope':'Whole entry wall time includes preprocessing, hashing, load and save; CUDA peaks refer to this process, not device-wide utilization.'}
    if torch.cuda.is_available():torch.cuda.reset_peak_memory_stats()
    started=time.perf_counter();original=sys.argv
    try:
        spec=importlib.util.spec_from_file_location('observed_production_entry',ROOT/'scripts'/name)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        if args.mode=='train':
            attr='SFTTrainer' if args.stage=='sft' else 'ContractDPOTrainer'
            setattr(module,attr,observed_trainer(getattr(module,attr)))
        sys.argv=[str(ROOT/'scripts'/name),*arguments];module.main();record['status']='complete'
    except BaseException as exc:
        record.update(status='failed',error_type=type(exc).__name__);raise
    finally:
        sys.argv=original;record.update(finished_utc=utc(),wall_seconds=time.perf_counter()-started)
        if torch.cuda.is_available():
            record.update(pytorch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),pytorch_peak_reserved_bytes=torch.cuda.max_memory_reserved())
        folder=args.telemetry.parent/(args.telemetry.stem+'-segments')
        write_json(folder/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'-'+uuid.uuid4().hex[:8]+'.json'),record)
        write_json(args.telemetry,record)


if __name__=='__main__':main()
