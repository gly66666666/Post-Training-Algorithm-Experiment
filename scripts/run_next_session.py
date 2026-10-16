#!/usr/bin/env python
"""Next server session: reuse/setup cu124 -> exact restore -> evaluate -> report -> small backup."""
import argparse
from contextlib import contextmanager
import copy
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import uuid

from backup_run import pack
from data_contracts import ROOT,file_sha256,require
from eval_suite import aggregate,render,run_suite,validate_plan
from experiment_telemetry import provenance
from restore_experiment import restore
from run_cloud_pipeline import (LoggedRunner,configure_sources,DEFAULT_HF_ENDPOINT,DEFAULT_PYPI_INDEX,
    DEFAULT_TORCH_INDEX,disk_check,ensure_no_manual_training,has_exports,https_source,install_commands,
    inspect_stage,nonnegative_finite,termination_signals,validate_setup_bootstrap,workflow_lock)
from training_runtime import write_json


class BudgetRunner(LoggedRunner):
    def __init__(self,*args,session_minutes=90,**kwargs):
        super().__init__(*args,**kwargs)
        self.per_step_timeout=self.timeout_seconds
        self.deadline=time.monotonic()+session_minutes*60 if session_minutes else None

    def step(self,*args,**kwargs):
        remaining=self.deadline-time.monotonic()-120 if self.deadline else None
        if remaining is not None:require(remaining>0,'Session time budget reached; preserving partial results and reserving time for backup')
        self.timeout_seconds=min(self.per_step_timeout or float('inf'),remaining) if remaining is not None else self.per_step_timeout
        return super().step(*args,**kwargs)


@contextmanager
def gpu_samples(path):
    stop=threading.Event()
    def worker():
        with path.open('w',encoding='utf-8',newline='\n') as output:
            output.write('timestamp,index,memory_used_mib,memory_total_mib,utilization_percent,power_w\n')
            while not stop.is_set():
                try:
                    text=subprocess.check_output(['nvidia-smi','--query-gpu=timestamp,index,memory.used,memory.total,utilization.gpu,power.draw','--format=csv,noheader,nounits'],text=True,stderr=subprocess.DEVNULL,timeout=5)
                    output.write(text);output.flush()
                except (OSError,subprocess.SubprocessError):break
                stop.wait(2)
    thread=threading.Thread(target=worker,daemon=True);thread.start()
    try:yield
    finally:stop.set();thread.join(timeout=6)


def ready_python(python,environment):
    code="from importlib.metadata import version; assert version('torch').split('+')[0]=='2.6.0'; assert version('transformers')=='4.56.2'; assert version('trl')=='0.22.2'; assert version('peft')=='0.17.1'"
    return subprocess.run([str(python),'-c',code],env=environment,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0


def setup_python(args,runner,environment,sources):
    env_dir=(ROOT/args.env_dir).absolute()
    require(env_dir.is_relative_to(ROOT) and env_dir!=ROOT,'Environment must be a subdirectory of the project')
    python=Path(args.python).absolute() if args.python else env_dir/('Scripts/python.exe' if os.name=='nt' else 'bin/python')
    ready=python.is_file() and ready_python(python,environment)
    if args.python:
        require(ready,'Selected Python does not match the pinned cu124 training profile')
    elif args.setup=='always' or not ready:
        require(args.setup!='never','Pinned environment missing; use --setup auto')
        require(not python.exists() or args.setup=='always','Existing environment differs; choose --env-dir .venv-next-cu124 or explicitly --setup always')
        validate_setup_bootstrap(env_dir)
        for name,command in install_commands(sys.executable,python,env_dir,sources):runner.step(name,command)
    require(python.is_file(),'Training Python missing')
    try:
        subprocess.run([str(python),'-c',"import matplotlib,markdown; assert matplotlib.__version__=='3.10.7'; assert markdown.__version__=='3.7'"],env=environment,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=True)
    except subprocess.CalledProcessError:
        require(args.setup!='never','Analysis packages missing; allow --setup auto to install requirements.analysis.txt')
        runner.step('install-analysis',[str(python),'-m','pip','install','--timeout','60','--retries','3','--index-url',sources['pypi_index'],'-r','requirements.analysis.txt'])
    runner.step('dependencies',[str(python),'-m','pip','check'])
    runner.step('cuda-profile',[str(python),'scripts/00_check_cu124.py','--require-cuda'])
    return python


def verify_source_bundle(root):
    manifest=root/'SOURCE_BUNDLE_MANIFEST.json'
    if not manifest.exists():return
    value=json.loads(manifest.read_text(encoding='utf-8'))
    for row in value['files']:
        # Notes/review CSVs may be edited; enforce runtime inputs and archive identity.
        critical=row['path'].startswith(('scripts/','configs/','templates/','data/','requirements')) or row['path'].endswith(('.sh','.cmd')) or row['path']=='experiments/2026-10-16-gpu-pilot/evidence/archive_inventory.json'
        if not critical:continue
        path=root/row['path']
        require(path.resolve().is_relative_to(root.resolve()) and not path.is_symlink(),'Unsafe source bundle path')
        require(path.is_file() and file_sha256(path)==row['sha256'],'Source bundle file missing/changed: '+row['path'])
    print('[ok] Source bundle member SHA256 checks')


def execute_ablation(name,config,source_root,output,python,runner,steps):
    import yaml
    cfg=yaml.safe_load((ROOT/config).read_text(encoding='utf-8'))
    cfg['model']=str((source_root/'outputs/sft-mini-zh/merged').resolve())
    destination=output/'ablations'/name;cfg['out_dir']=str(destination)
    generated=output/'configs'/(name+'.yaml');generated.parent.mkdir(parents=True,exist_ok=True)
    text=yaml.safe_dump(cfg,allow_unicode=True,sort_keys=False)
    if generated.exists():require(generated.read_text(encoding='utf-8')==text,'Generated ablation config changed; use a new --output-root')
    else:generated.write_text(text,encoding='utf-8',newline='\n')
    state=inspect_stage(destination)
    command=[str(python),'scripts/05_dpo.py','--config',str(generated),'--out_dir',str(destination),'--max_steps',str(steps)]
    if state['status']!='fresh':
        runner.step(name+'-validate-resume',command+['--resume_from_checkpoint',state['checkpoint'],'--validate_only'])
    if state['status'] in ('fresh','paused'):
        observed=[str(python),'scripts/observed_entry.py','train','--stage','dpo','--telemetry',str(output/(name+'-process.json')),'--',*command[2:],'--merge']
        if state['status']=='paused':observed+=['--resume_from_checkpoint',state['checkpoint']]
        runner.step(name+'-train',observed)
    state=inspect_stage(destination);require(state['status']=='complete',f'{name}: exports incomplete; preserve output and inspect logs')
    runner.step(name+'-verify-export',[str(python),'scripts/cloud_checks.py','export',str(destination),state['checkpoint']])
    return destination/'merged'


def planned(args,plan):
    stages=['offline checks','reuse/setup pinned environment','CUDA check','optional exact ZIP restore','baseline generation and scoring']
    if args.task in ('full','ablate'):stages+=['four DPO controls','seven-model generation comparison with reused baseline predictions']
    if args.task=='full':stages+=['128 training-only sampled candidates']
    stages+=['unified reports','small results backup']
    return {'task':args.task,'check_only':args.check_only,'setup':args.setup,'default_action':'One session: evaluate existing models, train four DPO controls, compare seven models, sample training-only candidates, back up',
        'evaluation':plan,'ablation_candidates':[{'name':'dpo-lr1e5','learning_rate':1e-5,'optimizer_steps':16},
            {'name':'dpo-steps48','learning_rate':5e-6,'optimizer_steps':48},
            {'name':'data-filtered60','learning_rate':5e-6,'optimizer_steps':15},
            {'name':'data-control60','learning_rate':5e-6,'optimizer_steps':15}],
        'requires_gpu_for_actual_run':True,'final_test_by_default':False,'max_session_minutes':args.max_session_minutes,
        'stages':stages,
        'original_models_and_checkpoints_modified':False}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--task',choices=['full','evaluate','ablate'],default='full')
    ap.add_argument('--plan',type=Path,default=ROOT/'configs/next_session.json')
    ap.add_argument('--plan-only',action='store_true');ap.add_argument('--check-only',action='store_true')
    ap.add_argument('--final-test',action='store_true',help='Explicitly evaluate the 48 held-out final-test questions')
    ap.add_argument('--archive',type=Path);ap.add_argument('--restore-dir',type=Path)
    ap.add_argument('--model-root',type=Path,default=ROOT);ap.add_argument('--output-root',type=Path,default=ROOT/'outputs/next-session')
    ap.add_argument('--cache-root',type=Path,default=ROOT/'.cache',help='Reuse an existing project .cache to avoid downloading model files again')
    ap.add_argument('--setup',choices=['auto','always','never'],default='auto');ap.add_argument('--env-dir',default='.venv-cu124');ap.add_argument('--python')
    ap.add_argument('--pypi-index',type=https_source,default=os.environ.get('CLOUD_PYPI_INDEX_URL',DEFAULT_PYPI_INDEX))
    ap.add_argument('--torch-index',type=https_source,default=os.environ.get('CLOUD_TORCH_INDEX_URL',DEFAULT_TORCH_INDEX))
    ap.add_argument('--hf-endpoint',type=https_source,default=os.environ.get('HF_ENDPOINT',DEFAULT_HF_ENDPOINT))
    ap.add_argument('--min-free-gb',type=nonnegative_finite,default=10)
    ap.add_argument('--step-timeout-minutes',type=nonnegative_finite,default=45)
    ap.add_argument('--max-session-minutes',type=nonnegative_finite,default=90,help='Whole workflow limit; reserves two minutes for saving small results; 0 disables')
    args=ap.parse_args()
    if args.final_test and args.task!='evaluate':ap.error('--final-test is a separate evaluation task, never an ablation-selection run')
    if args.archive and args.model_root!=ROOT:ap.error('--archive selects restored model root; omit --model-root')
    plan=validate_plan(json.loads(args.plan.read_text(encoding='utf-8')))
    require(plan['split']=='validation' and Path(plan['data']).name=='eval_validation.jsonl','Input plan must use the validation set; only --final-test can open the held-out test')
    if args.task!='evaluate':require({'base','sft','dpo'}<={m['label'] for m in plan['models']},'Full/ablation plan requires base, sft and dpo labels')
    if args.final_test:plan.update(split='test',data='data/mini_zh/eval_test.jsonl')
    if args.plan_only:print(json.dumps(planned(args,plan),ensure_ascii=False,indent=2));return 0
    output=args.output_root.resolve();require(output.is_relative_to(ROOT/'outputs') and output!=ROOT/'outputs','Output must be inside project outputs/')
    environment=dict(os.environ);sources=configure_sources(environment,args.pypi_index,args.torch_index,args.hf_endpoint)
    cache=args.cache_root.resolve()
    for key,value in {'HF_HOME':cache/'huggingface','HF_HUB_CACHE':cache/'huggingface/hub','HF_DATASETS_CACHE':cache/'huggingface/datasets','TMPDIR':cache/'tmp','XDG_CACHE_HOME':cache,'MPLCONFIGDIR':cache/'matplotlib'}.items():
        environment[key]=str(value)
        if not args.check_only:value.mkdir(parents=True,exist_ok=True)
    for key in ('TRANSFORMERS_CACHE','HUGGINGFACE_HUB_CACHE'):environment.pop(key,None)
    environment.update(PYTHONUTF8='1',PYTHONUNBUFFERED='1',TOKENIZERS_PARALLELISM='false',PIP_NO_INPUT='1')
    stamp=datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:6]
    runner=None
    try:
        with termination_signals(),workflow_lock(ROOT/'outputs/.cloud-pipeline.lock'):
            ensure_no_manual_training(ROOT)
            verify_source_bundle(ROOT)
            runner=BudgetRunner(ROOT,output/'runs'/stamp,environment,args.step_timeout_minutes*60,session_minutes=args.max_session_minutes)
            runner.summary['requested_plan']=planned(args,plan);runner.save()
            for name,command in [('repository',[sys.executable,'scripts/00_check_repo.py']),
                ('offline-tests',[sys.executable,'-m','unittest','discover','-s','tests','-p','test_*.py','-q']),
                ('data-audit',[sys.executable,'scripts/prepare_next_session.py','--prepare-data-controls','--output',str(output/'data-audit')])]:runner.step(name,command)
            if args.check_only:
                if args.archive:runner.summary['archive_inventory']=restore(args.archive,args.restore_dir or output/'restored',True,ROOT/'experiments/2026-10-16-gpu-pilot/evidence/archive_inventory.json')
                runner.summary.update(status='checks_only_passed',gpu_generation_executed=False,finished_utc=datetime.now(timezone.utc).isoformat());runner.save()
                print('[checks-only] No installation, model download, model generation or training executed');return 0
            require(os.name=='posix','Actual next-session GPU execution targets Linux; use --check-only on Windows')
            disk_check(ROOT,args.min_free_gb)
            python=setup_python(args,runner,environment,sources)
            freeze=runner.step('environment-lock',[str(python),'-m','pip','freeze'],capture=True)
            (runner.log_dir/'environment.lock.txt').write_text(freeze,encoding='utf-8',newline='\n')
            source_root=args.model_root.resolve()
            if args.archive:
                source_root=(args.restore_dir or output/'restored/original-gpu-pilot').resolve()
                require(source_root.is_relative_to(ROOT/'outputs'),'Restore directory must be inside outputs/')
                # Long extraction also runs through LoggedRunner for timeout/interruption cleanup.
                runner.step('restore-original-merged',[str(python),'scripts/restore_experiment.py',str(args.archive.resolve()),'--destination',str(source_root)])
            for stage in ('sft','dpo'):
                folder=source_root/f'outputs/{stage}-mini-zh/merged'
                require((folder/'config.json').is_file(),f'Missing original {stage} merged model at {folder}; pass --archive or --model-root')
            with gpu_samples(runner.log_dir/'device-wide-gpu.csv'):
                evaluation=output/('final-test' if args.final_test else 'validation')
                plan_path=output/'configs'/('evaluation-test.json' if args.final_test else 'evaluation-validation.json')
                write_json(plan_path,plan)
                runner.step('evaluation-suite',[str(python),'scripts/eval_suite.py','run','--plan',str(plan_path),'--output',str(evaluation),'--model-root',str(source_root),'--device','cuda'])
                if args.task in ('full','ablate'):
                    models=[]
                    for name,config,steps in [('dpo-lr1e5','configs/next_dpo_lr1e5.yaml',16),('dpo-steps48','configs/next_dpo_steps48.yaml',48),
                        ('data-filtered60','configs/next_dpo_filtered60.yaml',15),('data-control60','configs/next_dpo_control60.yaml',15)]:
                        disk_check(ROOT,args.min_free_gb)
                        model=execute_ablation(name,config,source_root,output,python,runner,steps)
                        models.append({'label':name,'model':str(model),'remote':False})
                    extended=copy.deepcopy(plan)
                    for model in extended['models']:
                        if not model.get('remote'):model['model']=str((source_root/model['model']).resolve())
                    extended['models']+=models;extended['comparisons']+=[['sft',m['label']] for m in models]+[['dpo',m['label']] for m in models]
                    extended['comparisons']+=[['data-control60','data-filtered60']]
                    target=output/'ablation-validation'
                    extended_path=output/'configs/evaluation-ablations.json';write_json(extended_path,extended)
                    runner.step('ablation-suite',[str(python),'scripts/eval_suite.py','run','--plan',str(extended_path),'--output',str(target),'--model-root',str(ROOT),'--device','cuda','--reuse-from',str(evaluation)])
                if args.task=='full':
                    runner.step('training-negative-candidates',[str(python),'scripts/observed_entry.py','candidates','--telemetry',str(output/'candidates/process.json'),'--',
                        '--model',str(source_root/'outputs/sft-mini-zh/merged'),'--data','data/mini_zh/pref_train.jsonl','--output',str(output/'candidates/candidates.jsonl'),
                        '--count','2','--limit','64','--max-new-tokens','64','--device','cuda'])
                runner.step('full-session-report',[str(python),'scripts/report_next_session.py','--output-root',str(output),
                    '--evaluation-dir',str(output/'ablation-validation' if args.task in ('full','ablate') else evaluation)])
            runner.summary.update(status='passed',finished_utc=datetime.now(timezone.utc).isoformat(),gpu_generation_executed=True,final_test=args.final_test);runner.save()
            backup=ROOT.parent/('next-session-results-'+stamp+'.zip')
            pack(ROOT,backup,result_root=output)
            runner.summary['results_backup']=str(backup);runner.save()
            print('[passed] Full report: '+str(output/'FULL_REPORT.md')+'\n[backup] '+str(backup)+'\nKeep original full backup; verify off-instance copies before shutting down.')
    except BaseException as exc:
        if runner is not None:
            runner.summary.update(status='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',error_type=type(exc).__name__,error=str(exc),finished_utc=datetime.now(timezone.utc).isoformat());runner.save_best_effort()
            try:pack(ROOT,ROOT.parent/('next-session-partial-'+stamp+'.zip'),result_root=output)
            except Exception as backup_error:print('[backup-incomplete] '+type(backup_error).__name__+'; original files retained',file=sys.stderr)
        if isinstance(exc,KeyboardInterrupt):print('[interrupted] Rerun the same command to validate and continue.');return 130
        raise
    return 0


if __name__=='__main__':raise SystemExit(main())
