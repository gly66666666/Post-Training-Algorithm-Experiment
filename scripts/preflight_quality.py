#!/usr/bin/env python3
"""Cheap offline source/data/capacity checks BEFORE installing the GPU environment."""
import argparse
import json
import math
from pathlib import Path
import shutil
import zipfile

from archive_evidence import inspect_entries,readonly_without_writer,signature
from data_contracts import ROOT,file_sha256,require
from training_runtime import write_json

GIB=2**30
PREFIX='outputs/reading-hans-session/'


def source_inventory(*,archive=None,model_root=None,identity=None,restore_root=None):
    require(bool(archive)!=bool(model_root),'Select exactly one source archive or model root')
    identity=identity or json.loads((ROOT/'results/2026-10-17-reading-hans-run/model-identity-contract.json').read_text(encoding='utf8'))
    names=['training/'+stage+'/merged/'+name for stage in ('sft','dpo')
        for name in ('model.safetensors','config.json','tokenizer.json','tokenizer_config.json')]
    names+=['training/sft/adapter/'+name for name in ('adapter_model.safetensors','adapter_config.json','tokenizer.json','tokenizer_config.json')]
    if archive:
        archive=Path(archive);require(archive.is_file(),'Source archive missing: '+str(archive));before=signature(archive)
        with readonly_without_writer(archive) as h,zipfile.ZipFile(h) as z:
            _,records,_=inspect_entries(z)
            require(all(PREFIX+n in records for n in names),'Model archive lacks required merged/adapter configuration or tokenizer files')
            for stage in ('sft','dpo'):
                require(records[PREFIX+'training/'+stage+'/merged/model.safetensors']['sha256']==identity['merged_weight_sha256'][stage],
                    'Archive manifest belongs to different '+stage+' weights')
                require(records[PREFIX+'training/'+stage+'/merged/tokenizer.json']['sha256']==identity['tokenizer_sha256'],'Tokenizer manifest differs')
            selected={n[len(PREFIX):]:r for n,r in records.items() if n.startswith(tuple(PREFIX+p for p in (
                'training/sft/merged/','training/dpo/merged/','training/sft/adapter/')))}
        require(signature(archive)==before,'Archive changed during preflight')
        kind='archive';restore=sum(r['bytes'] for r in selected.values())
        restore_remaining=sum(max(0,r['bytes']-((Path(restore_root)/n).stat().st_size if restore_root and (Path(restore_root)/n).is_file() else 0))
            for n,r in selected.items())
    else:
        root=Path(model_root).resolve();require(root.is_dir(),'Source model directory missing: '+str(root))
        require(all((root/n).is_file() for n in names),'Source model directory lacks required merged/adapter configuration or tokenizer files')
        selected={n:{'bytes':(root/n).stat().st_size} for n in names}
        for stage in ('sft','dpo'):
            require(file_sha256(root/'training'/stage/'merged/tokenizer.json')==identity['tokenizer_sha256'],'Source tokenizer differs')
        kind='existing_models';restore=restore_remaining=0
    weight=selected['training/sft/merged/model.safetensors']['bytes']
    adapter=selected['training/sft/adapter/adapter_model.safetensors']['bytes']
    require(weight>0 and adapter>0,'Empty source model files')
    return {'kind':kind,'merged_weight_bytes':weight,'adapter_weight_bytes':adapter,'restore_bytes':restore,'restore_remaining_bytes':restore_remaining,
        'full_crc_and_weight_sha_verified':False,
        'scope':'ZIP central directory, declared manifest identity and sizes, or existing layout/tokenizer only; full CRC/weight SHA follows before inference'}


def capacity_budget(source,*,task='full',backup_mode='full',reserve_gib=12.,environment_gib=8.,existing_training_bytes=0,all_training_bytes=0):
    require(task in ('full','diagnose') and backup_mode in ('full','results'),'Unknown budget scope')
    require(all(math.isfinite(x) and x>=0 for x in (reserve_gib,environment_gib)),'Invalid disk allowance')
    stages=5 if task=='full' else 2
    # A stage keeps merged + adapter + at most two checkpoints. Adam moments
    # occupy about 2 adapter sizes; checkpoint also contains an adapter and metadata.
    per_stage=source['merged_weight_bytes']+source['adapter_weight_bytes']+2*(3*source['adapter_weight_bytes']+2**20)
    training=stages*per_stage
    require(existing_training_bytes>=0 and all_training_bytes>=0,'Invalid observed training size')
    parts={'selective_restore':source.get('restore_remaining_bytes',source['restore_bytes']),'base_model_cache':source['merged_weight_bytes'],
        'new_training_exports_and_checkpoints':max(0,training-existing_training_bytes),
        'new_full_model_backup':max(training,all_training_bytes) if backup_mode=='full' else 0,
        'environment_install_allowance':math.ceil(environment_gib*GIB),'free_space_reserve':math.ceil(max(3.,reserve_gib)*GIB)}
    return {'task':task,'training_stages_at_most':stages,'backup_mode':backup_mode,'components_bytes':parts,
        'existing_training_bytes_credited':min(training,existing_training_bytes),
        'required_free_bytes':sum(parts.values()),'required_free_gib':round(sum(parts.values())/GIB,2),
        'assumptions':['Conservative fresh-run peak estimate, not a measured usage or cloud bill',
            'Counts five possible training exports for full, two for diagnose; early gates may use less',
            'Original source ZIP already occupies disk and is NOT added again to currently free-space requirement',
            'Base cache and environment allowance counted even when already cached; resumed runs may need less',
            'No automatic deletion of checkpoints, original downloads or existing environments']}


def preflight(plan,*,archive=None,model_root=None,task='full',backup_mode='full',reserve_gib=12.,root=ROOT,session_root=None):
    root=Path(root);folder=root/plan['data_dir'];manifest=json.loads((folder/'manifest.json').read_text(encoding='utf8'))
    require(file_sha256(folder/'manifest.json')==plan['data_manifest_sha256'],'Frozen data manifest changed')
    for name,row in manifest['files'].items():
        require(file_sha256(folder/name)==row['sha256'],'Frozen data bytes differ: '+name)
    if session_root:
        session_root=Path(session_root).resolve()
        require(session_root.is_relative_to(root.resolve()/'outputs'),'Session directory must stay under project outputs/')
    source=source_inventory(archive=archive,model_root=model_root,restore_root=session_root/'restored' if session_root else None)
    all_files=[p for p in (session_root/'training').rglob('*') if p.is_file()] if session_root else []
    stages={'micro-control','micro-eos'} | ({'sft-eos','dpo-eos-1','dpo-eos-2'} if task=='full' else set())
    existing=sum(p.stat().st_size for p in all_files if p.relative_to(session_root/'training').parts[0] in stages)
    budget=capacity_budget(source,task=task,backup_mode=backup_mode,reserve_gib=reserve_gib,
        existing_training_bytes=existing,all_training_bytes=sum(p.stat().st_size for p in all_files))
    free=shutil.disk_usage(root).free;passed=free>=budget['required_free_bytes']
    return {'status':'passed' if passed else 'insufficient_disk','source':source,'capacity':budget,
        'available_free_bytes':free,'available_free_gib':round(free/GIB,2),'data_file_hashes_verified':len(manifest['files']),
        'final_test_generated_or_scored':False,'cuda_checked':False,'environment_installed':False,
        'remedy':None if passed else 'Use a larger data disk, reuse verified existing model folders/environment, or choose --task diagnose / --backup-mode results; preserve original models'}


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--plan',type=Path,default=ROOT/'configs/quality_session.json')
    source=ap.add_mutually_exclusive_group(required=True);source.add_argument('--archive',type=Path);source.add_argument('--model-root',type=Path)
    ap.add_argument('--task',choices=['full','diagnose'],default='full');ap.add_argument('--backup-mode',choices=['full','results'],default='full')
    ap.add_argument('--min-free-gb',type=float,default=12.);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--session-root',type=Path,help='Credit already occupied restore/training files when forecasting remaining disk');args=ap.parse_args()
    from run_quality_session import validate_plan
    try:
        plan=validate_plan(json.loads(args.plan.read_text(encoding='utf8')))
        result=preflight(plan,archive=args.archive,model_root=args.model_root,task=args.task,backup_mode=args.backup_mode,
            reserve_gib=args.min_free_gb,session_root=args.session_root)
    except (OSError,ValueError,KeyError,zipfile.BadZipFile) as exc:
        result={'status':'invalid_inputs','error':str(exc),'environment_installed':False,'cuda_checked':False}
    write_json(args.output,result);print(json.dumps(result,ensure_ascii=False,indent=2))
    return 0 if result['status']=='passed' else 2


if __name__=='__main__':raise SystemExit(main())
