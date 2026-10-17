#!/usr/bin/env python
"""One rental: pinned setup -> new SFT -> three DPO controls -> source-aware evaluation -> backups."""
import argparse
import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys
import uuid

from backup_run import pack
from data_contracts import ROOT, digest, file_sha256, require
from prepare_reading_zh import VERSION, audit
from run_next_session import BudgetRunner, gpu_samples, setup_python, verify_source_bundle
from run_cloud_pipeline import (configure_sources, DEFAULT_HF_ENDPOINT, DEFAULT_PYPI_INDEX, DEFAULT_TORCH_INDEX,
    disk_check, ensure_no_manual_training, https_source, inspect_stage, nonnegative_finite,
    termination_signals, workflow_lock)
from training_runtime import write_json


def validate_reading_plan(plan):
    require(plan.get('schema_version')==1 and plan.get('data_dir')=='data/'+VERSION, 'Unexpected reading plan/data version')
    require(file_sha256(ROOT/plan['data_dir']/'manifest.json')==plan['data_manifest_sha256'], 'Reading manifest changed')
    require(plan.get('training_script')=='Hans' and plan.get('text_transform')=='opencc_tw2s_spans_v1', 'Expected all-Simplified plan')
    require(plan['base_revision']=='8faed761d45a263340a0528343f099c05c9a4323', 'Base model revision changed')
    require([(j['name'],j['stage'],j['steps']) for j in plan['training']]==[
        ('sft','sft',384),('dpo','dpo',384),('dpo-lr1e5','dpo',384),('dpo-steps768','dpo',768)], 'Unexpected reading jobs')
    return plan


def description(plan, args):
    return {'task':args.task,'data_manifest_sha256':plan['data_manifest_sha256'],
        'sft_rows':3072,'preference_pairs':1536,'preference_review':'Automatic provenance/span/risk checks; not human preference approval',
        'training':plan['training'] if args.task=='full' else plan['training'][:1] if args.task=='sft' else [],
        'evaluation_rows_per_model':512 if args.final_test else 256,'models':2 if args.task=='sft' else 5,
        'data_version':VERSION,'training_script':'Hans','source_breakdown':['cmrc2018 / simplified','drcd / converted to simplified'],
        'fresh_base_start':True,'original_pilot_archive_required':False,
        'max_session_minutes':args.max_session_minutes,'automatic_instance_shutdown':False,'backup_mode':args.backup_mode,
        'final_test':args.final_test}


def train_job(job, output, python, runner, minimum_free):
    name, stage = job['name'],job['stage']; destination=output/'training'/name
    config=output/'configs'/(name+'.yaml'); entry='scripts/01_sft.py' if stage=='sft' else 'scripts/05_dpo.py'
    command=[str(python),entry,'--config',str(config),'--out_dir',str(destination),'--max_steps',str(job['steps'])]
    state=inspect_stage(destination)
    if state['status']!='fresh':
        runner.step(name+'-validate-resume',command+['--resume_from_checkpoint',state['checkpoint'],'--validate_only'])
    if state['status'] in ('fresh','paused'):
        disk_check(ROOT,minimum_free)
        observed=[str(python),'scripts/observed_entry.py','train','--stage',stage,'--telemetry',str(output/(name+'-process.json')),'--',*command[2:],'--merge']
        if state['status']=='fresh' and job.get('resume_smoke'):
            runner.step(name+'-stop-at-2',observed+['--stop_after_steps','2'])
            state=inspect_stage(destination);require(state['status']=='paused' and state['global_step']==2,'Expected complete step-2 checkpoint')
            runner.step(name+'-validate-step2',command+['--resume_from_checkpoint',state['checkpoint'],'--validate_only'])
        if state['status']=='paused':observed+=['--resume_from_checkpoint',state['checkpoint']]
        runner.step(name+'-train',observed)
        state=inspect_stage(destination)
    if state['status']=='trained_without_exports':
        disk_check(ROOT,minimum_free)
        runner.step(name+'-repair-final-export',[str(python),'scripts/reading_checks.py','export','--config',str(config),'--checkpoint',state['checkpoint']])
        state=inspect_stage(destination)
    require(state['status']=='complete',name+': final checkpoint/export incomplete')
    runner.step(name+'-verify-export',[str(python),'scripts/cloud_checks.py','export',str(destination),state['checkpoint']])
    runner.summary['stages'][name]=state;runner.save()


def evaluation_plan(plan, output, final_test=False, sft_only=False):
    labels=['sft'] if sft_only else [job['name'] for job in plan['training']]
    return {'schema_version':1,'data_version':VERSION,'training_script':'Hans','split':'test' if final_test else 'validation',
        'data':plan['data_dir']+('/eval_test.jsonl' if final_test else '/eval_validation.jsonl'),
        'seed':42,'max_new_tokens':64,'max_input_tokens':1536,'bootstrap':2000,
        'models':[{'label':'base','model':plan['base_model'],'revision':plan['base_revision'],'remote':True}]+
            [{'label':label,'model':str(output/'training'/label/'merged'),'remote':False} for label in labels],
        'comparisons':[['base','sft']]+([] if sft_only else [['sft',label] for label in labels if label!='sft']+
            [['dpo','dpo-lr1e5'],['dpo','dpo-steps768']])}


def backups(output, mode, stamp):
    result=ROOT.parent/('reading-results-'+stamp+'.zip');pack(ROOT,result,result_root=output)
    full=None
    if mode=='full' and (output/'training').is_dir():
        folders=[output/'training',output/'configs',ROOT/('data/'+VERSION)]
        bytes_needed=sum(p.stat().st_size for folder in folders for p in folder.rglob('*') if p.is_file())
        require(shutil.disk_usage(ROOT).free>bytes_needed+2*2**30,
                'Small results saved, but full backup needs more free disk. Preserve models and use --backup-mode results or a larger disk.')
        full=ROOT.parent/('reading-models-'+stamp+'.zip')
        pack(ROOT,full,includes=[p.relative_to(ROOT).as_posix() for p in folders])
    return {'results':str(result),'models':str(full) if full else None,
        'warning':'Results ZIP excludes weights; models ZIP includes full checkpoints plus SFT starting weights. Keep the source ZIP too.'}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--task',choices=['full','sft','evaluate'],default='full')
    ap.add_argument('--check-only',action='store_true');ap.add_argument('--plan-only',action='store_true')
    ap.add_argument('--final-test',action='store_true')
    ap.add_argument('--plan',type=Path,default=ROOT/'configs/reading_session.json')
    ap.add_argument('--output-root',type=Path,default=ROOT/'outputs/reading-hans-session')
    ap.add_argument('--cache-root',type=Path,default=ROOT/'.cache');ap.add_argument('--env-dir',default='.venv-cu124');ap.add_argument('--python')
    ap.add_argument('--setup',choices=['auto','always','never'],default='auto')
    ap.add_argument('--pypi-index',type=https_source,default=os.environ.get('CLOUD_PYPI_INDEX_URL',DEFAULT_PYPI_INDEX))
    ap.add_argument('--torch-index',type=https_source,default=os.environ.get('CLOUD_TORCH_INDEX_URL',DEFAULT_TORCH_INDEX))
    ap.add_argument('--hf-endpoint',type=https_source,default=os.environ.get('HF_ENDPOINT',DEFAULT_HF_ENDPOINT))
    ap.add_argument('--min-free-gb',type=nonnegative_finite,default=10)
    ap.add_argument('--step-timeout-minutes',type=nonnegative_finite,default=90)
    ap.add_argument('--max-session-minutes',type=nonnegative_finite,default=180)
    ap.add_argument('--backup-mode',choices=['full','results'],default='full')
    args=ap.parse_args()
    if args.final_test and args.task!='evaluate':ap.error('Final test requires --task evaluate; never train/select on final test')
    plan=validate_reading_plan(json.loads(args.plan.read_text(encoding='utf-8')))
    if args.plan_only:print(json.dumps(description(plan,args),ensure_ascii=False,indent=2));return 0
    output=args.output_root.resolve();require(output.is_relative_to(ROOT/'outputs') and output!=ROOT/'outputs','Output outside project outputs/')
    environment=dict(os.environ);sources=configure_sources(environment,args.pypi_index,args.torch_index,args.hf_endpoint)
    cache=args.cache_root.resolve()
    for key,folder in {'HF_HOME':cache/'huggingface','HF_HUB_CACHE':cache/'huggingface/hub','HF_DATASETS_CACHE':cache/'huggingface/datasets',
                       'TMPDIR':cache/'tmp','XDG_CACHE_HOME':cache,'MPLCONFIGDIR':cache/'matplotlib'}.items():
        environment[key]=str(folder)
        if not args.check_only:folder.mkdir(parents=True,exist_ok=True)
    for key in ('TRANSFORMERS_CACHE','HUGGINGFACE_HUB_CACHE'):environment.pop(key,None)
    environment.update(PYTHONUTF8='1',PYTHONUNBUFFERED='1',TOKENIZERS_PARALLELISM='false',PIP_NO_INPUT='1')
    stamp=datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:6];runner=None
    try:
        with termination_signals(),workflow_lock(ROOT/'outputs/.cloud-pipeline.lock'):
            ensure_no_manual_training(ROOT);verify_source_bundle(ROOT)
            runner=BudgetRunner(ROOT,output/'runs'/stamp,environment,args.step_timeout_minutes*60,session_minutes=args.max_session_minutes)
            runner.summary['requested_plan']=description(plan,args);runner.save()
            runner.step('repository',[sys.executable,'scripts/00_check_repo.py'])
            runner.step('offline-tests',[sys.executable,'-m','unittest','discover','-s','tests','-p','test_*.py','-q'])
            runner.step('reading-data-audit',[sys.executable,'scripts/prepare_reading_zh.py','--audit'])
            audit(ROOT/plan['data_dir'])
            if args.check_only:
                runner.summary.update(status='checks_only_passed',gpu_training_executed=False);runner.save()
                print('[passed] Expanded CMRC/DRCD checks. No environment install, model download or training.');return 0
            require(os.name=='posix','Actual GPU session requires Linux; use --check-only locally')
            disk_check(ROOT,args.min_free_gb);python=setup_python(args,runner,environment,sources)
            runner.step('reading-dependencies',[str(python),'-m','pip','install','--index-url',sources['pypi_index'],'--timeout','60','--retries','3','-r','requirements.reading.txt'])
            runner.step('full-simplified-text-audit',[str(python),'scripts/prepare_reading_zh.py','--audit','--script-audit'])
            runner.step('reading-pip-check',[str(python),'-m','pip','check'])
            freeze=runner.step('environment-lock',[str(python),'-m','pip','freeze'],capture=True)
            (runner.log_dir/'environment.lock.txt').write_text(freeze,encoding='utf-8',newline='\n')
            contract={'plan_sha256':digest(plan),'data_manifest_sha256':plan['data_manifest_sha256'],'plan':plan}
            contract_path=output/'reading_contract.json'
            if contract_path.exists():require(json.loads(contract_path.read_text(encoding='utf-8'))==contract,'Reading plan changed; use a new output root')
            else:write_json(contract_path,contract)
            runner.step('generate-configs',[str(python),'scripts/reading_checks.py','configs','--plan',str(args.plan),'--output-root',str(output)])
            api=[str(python),'scripts/00_lint_config.py']
            for job in plan['training']:api+=['--config',str(output/'configs'/(job['name']+'.yaml'))]
            runner.step('training-config-api',api)
            runner.step('all-data-token-check',[str(python),'scripts/reading_checks.py','tokens','--plan',str(args.plan),'--output',str(output/'all-data-token-report.json')])
            jobs=plan['training'] if args.task=='full' else plan['training'][:1] if args.task=='sft' else []
            with gpu_samples(runner.log_dir/'device-wide-gpu.csv'):
                for job in jobs:train_job(job,output,python,runner,args.min_free_gb)
                evaluation=output/('final-test' if args.final_test else 'validation-sft' if args.task=='sft' else 'validation')
                generated=output/'configs'/('evaluation-test.json' if args.final_test else 'evaluation-validation.json')
                write_json(generated,evaluation_plan(plan,output,args.final_test,args.task=='sft'))
                runner.step('fair-generation-suite',[str(python),'scripts/eval_suite.py','run','--plan',str(generated),'--output',str(evaluation),'--device','cuda'])
                runner.step('source-aware-report',[str(python),'scripts/report_reading_session.py','--output-root',str(output),'--evaluation',str(evaluation)])
            runner.summary.update(status='training_evaluation_passed',finished_utc=datetime.now(timezone.utc).isoformat());runner.save()
            receipt=backups(output,args.backup_mode,stamp);write_json(output/'backup_receipt.json',receipt)
            runner.summary.update(status='passed',backups=receipt);runner.save()
            print('[passed] '+str(evaluation/'source-report/READING_REPORT.md')+'\n[backups] '+json.dumps(receipt,ensure_ascii=False)+
                  '\nDownload and verify backups, then shut down through the provider console. This script does not stop billing.');return 0
    except BaseException as exc:
        if runner:
            runner.summary.update(status='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',error_type=type(exc).__name__,error=str(exc));runner.save_best_effort()
            try:pack(ROOT,ROOT.parent/('reading-partial-'+stamp+'.zip'),result_root=output)
            except Exception as error:print('[partial-backup-failed] '+str(error),file=sys.stderr)
        if isinstance(exc,KeyboardInterrupt):print('[interrupted] Repeat the identical command to validate and resume.');return 130
        raise


if __name__=='__main__':raise SystemExit(main())
