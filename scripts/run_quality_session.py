#!/usr/bin/env python3
"""One environment: diagnose -> controlled micro repair -> quality gates -> SFT/DPO -> evaluate -> backup."""
import argparse
from datetime import datetime,timezone
import json
import os
import subprocess
from pathlib import Path
import sys
import uuid

from data_contracts import ROOT,digest,file_sha256,read_jsonl,require
from quality_contracts import next_action,parity_report,prepare_samples,quality_gate
from quality_session import backups,immutable,report,training_config
from run_cloud_pipeline import (configure_sources,DEFAULT_HF_ENDPOINT,DEFAULT_PYPI_INDEX,DEFAULT_TORCH_INDEX,
    disk_check,ensure_no_manual_training,https_source,nonnegative_finite,termination_signals,workflow_lock)
from run_next_session import BudgetRunner,gpu_samples,setup_python,verify_source_bundle
from run_reading_session import train_job
from training_runtime import write_json,model_files_fingerprint


class QualityFailure(RuntimeError):pass


def branch_flow(micro,repair,dpo,evaluate):
    """Single authoritative failure branch, also exercised with fake actions in unit tests."""
    gate=micro()
    if not gate['passed']:return 'micro_quality_failed'
    gate=repair()
    if not gate['passed']:return 'sft_quality_failed'
    dpo();evaluate();return 'completed'


def validate_plan(plan):
    require(plan['schema_version']==1 and plan['data_dir']=='data/reading_zh_hans_v2','Unexpected quality plan')
    require(file_sha256(ROOT/plan['data_dir']/'manifest.json')==plan['data_manifest_sha256'],'Frozen data manifest changed')
    require(plan['seed']==42 and plan['sample_count']==32 and plan['base_revision']=='8faed761d45a263340a0528343f099c05c9a4323','Unexpected diagnostic identity')
    require(all(type(plan[k]) is int and plan[k]>0 for k in ('micro_steps','repair_steps','dpo_steps')),'Invalid optimizer steps')
    require(len(plan['dpo_learning_rates'])==2 and all(0<x<.001 for x in plan['dpo_learning_rates']),'Expected two bounded DPO controls')
    for key in ('micro_gate','validation_gate'):
        p=plan[key]
        require(0<=p['min_em_percent']<=100 and all(0<=p[k]<=1 for k in ('min_nonempty_rate','min_natural_stop_rate','max_mean_repetition')),'Invalid quality threshold')
        require(p['eos_token_id']==151645,'Expected actual Qwen chat EOS')
        require(p['special_token_floor']==151643 and p['max_unexpected_control_rate']==0.,'Unexpected chat/control-token policy')
    return plan


def description(plan,task='full'):
    flow=['offline_source_data_disk_preflight','environment_once','original_base_sft_dpo_token_probes','old_sft_adapter_merge_parity',
        '32_train_rows_linear_lora_control_vs_eos_row_repair','micro_quality_gate',
        '3072_row_sft_continuation','32_validation_rows_quality_gate','two_1536_pair_dpo_controls','six_model_256_question_validation','backup']
    return {'task':task,'flow':flow if task=='full' else flow[:6]+['backup'],
        'failure_branches':{'micro':'skip full SFT, DPO and 256-question suite; save evidence/backups',
            'sft':'skip DPO and suite; save evidence/backups','parity_or_runtime':'stop child, preserve partial state/backups'},
        'plan':plan,'not_executed_by_plan_only':True,'final_512_questions_used':False,'automatic_shutdown':False,
        'recommended_disk_gb':100,'recommended_gpu':'One >=24 GiB GPU; actual availability checked before training'}


def probe(python,runner,output,name,model,data,limits='64',adapter=None,revision=None):
    contract={'model':str(model),'adapter':str(adapter) if adapter else None,'revision':revision,
        'weights':model_files_fingerprint(model),'adapter_weights':model_files_fingerprint(adapter) if adapter else None,
        'adapter_config_sha256':file_sha256(Path(adapter)/'adapter_config.json') if adapter else None,
        'data_sha256':file_sha256(data),'limits':limits,'diagnose_sha256':file_sha256(ROOT/'scripts/diagnose_reading.py')}
    parent=output/'probes'/name;immutable(parent/'contract.json',contract)
    # Keep interrupted predictions untouched, start a new bounded attempt.
    for folder in sorted(parent.glob('attempt-*')):
        summary=folder/'summary.json'
        if summary.exists():
            result=json.loads(summary.read_text(encoding='utf8'))
            if result.get('status')=='complete':
                for cap in limits.split(','):
                    require(file_sha256(folder/f'predictions-{cap}.jsonl')==result['prediction_file_sha256'][cap],'Completed probe predictions changed')
                    predictions=read_jsonl(folder/f'predictions-{cap}.jsonl')
                    quality_gate(read_jsonl(data,'eval'),predictions,{
                        'min_nonempty_rate':0.,'min_natural_stop_rate':0.,'min_em_percent':0.,'max_mean_repetition':1.,'eos_token_id':result['eos_token_id']})
                require(file_sha256(folder/'teacher-eos.json')==result['teacher_eos_file_sha256'],'Completed EOS diagnostic changed')
                return folder
    folder=parent/('attempt-'+uuid.uuid4().hex[:8])
    command=[str(python),'scripts/diagnose_reading.py','probe','--model',str(model),'--data',str(data),'--output',str(folder),'--token-limits',limits]
    if adapter:command+=['--adapter',str(adapter)]
    if revision:command+=['--revision',revision]
    runner.step('probe-'+name,command);return folder


def execute(plan,args,runner,python,output,state):
    restored=output/'source-models.json'
    command=[str(python),'scripts/quality_session.py','--output',str(restored)]
    if args.archive:command+=['--archive',str(args.archive.resolve()),'--destination',str(output/'restored'),
        '--receipt',str(output/'source-archive-verification.json')]
    else:command+=['--model-root',str(args.model_root.resolve())]
    runner.step('verify-restore-source-models',command)
    source=json.loads(restored.read_text(encoding='utf8'));validation=output/'samples/probe_validation.jsonl'
    base_probe=probe(python,runner,output,'base',plan['base_model'],validation,'32,64,128',revision=plan['base_revision'])
    sft_probe=probe(python,runner,output,'old-sft',source['sft'],validation,'32,64,128')
    probe(python,runner,output,'old-dpo',source['dpo'],validation,'32,64,128')
    adapter_probe=probe(python,runner,output,'old-sft-adapter',plan['base_model'],validation,'64',
        adapter=source['sft_adapter'],revision=plan['base_revision'])
    parity=parity_report(read_jsonl(adapter_probe/'predictions-64.jsonl'),read_jsonl(sft_probe/'predictions-64.jsonl'))
    write_json(output/'gates/old-sft-parity.json',parity)
    if not parity['passed']:raise QualityFailure('Old SFT adapter/merged parity gate failed; inspect raw tokens and starting weights')
    micro_eval=output/'samples/micro_eval.jsonl'

    def trained(name,stage,model,steps,lr,*,fixed=False,micro=False):
        training_config(output,name,stage,model,plan,fixed=fixed,micro=micro,learning_rate=lr)
        train_job({'name':name,'stage':stage,'steps':steps,'resume_smoke':not micro},output,python,runner,args.min_free_gb)
        return output/'training'/name/'merged'

    def gate(name,model,data,policy):
        folder=probe(python,runner,output,name,model,data)
        value=quality_gate(read_jsonl(data,'eval'),read_jsonl(folder/'predictions-64.jsonl'),policy)
        state['gates'][name]=value;write_json(output/'gates'/(name+'.json'),value);report(output,state)
        return value

    def micro():
        control=trained('micro-control','sft',source['sft'],plan['micro_steps'],plan['micro_learning_rate'],micro=True)
        gate('micro-control-train',control,micro_eval,plan['micro_gate'])
        repaired=trained('micro-eos','sft',source['sft'],plan['micro_steps'],plan['micro_learning_rate'],fixed=True,micro=True)
        # Gate whole-output memorization on exactly the 32 training questions.
        return gate('micro-eos-train',repaired,micro_eval,plan['micro_gate'])

    def repair():
        model=trained('sft-eos','sft',source['sft'],plan['repair_steps'],plan['repair_learning_rate'],fixed=True)
        # A new independent full continuation; not initialized from the overfitted micro model.
        parity_adapter=probe(python,runner,output,'repaired-sft-adapter',source['sft'],validation,
            adapter=output/'training/sft-eos/adapter')
        parity_merged=probe(python,runner,output,'repaired-sft',model,validation)
        check=parity_report(read_jsonl(parity_adapter/'predictions-64.jsonl'),read_jsonl(parity_merged/'predictions-64.jsonl'))
        write_json(output/'gates/repaired-sft-parity.json',check)
        if not check['passed']:raise QualityFailure('Repaired SFT adapter/merged parity failed')
        return gate('sft-eos-validation',model,validation,plan['validation_gate'])

    def dpo():
        for index,lr in enumerate(plan['dpo_learning_rates'],1):
            model=trained('dpo-eos-'+str(index),'dpo',output/'training/sft-eos/merged',plan['dpo_steps'],lr)
            gate('dpo-eos-'+str(index)+'-validation',model,validation,plan['validation_gate'])

    def evaluate():
        models=[{'label':'base','model':plan['base_model'],'revision':plan['base_revision'],'remote':True},
            {'label':'old-sft','model':source['sft'],'remote':False},{'label':'old-dpo','model':source['dpo'],'remote':False}]
        models += [{'label':name,'model':str(output/'training'/name/'merged'),'remote':False} for name in ('sft-eos','dpo-eos-1','dpo-eos-2')]
        suite={'schema_version':1,'split':'validation','seed':42,'max_new_tokens':64,'max_input_tokens':1536,'bootstrap':2000,
            'experiment_context':'eos_repair','data_version':'reading_zh_hans_v2',
            'data':plan['data_dir']+'/eval_validation.jsonl','models':models,
            'comparisons':[['old-sft','sft-eos'],['sft-eos','dpo-eos-1'],['sft-eos','dpo-eos-2']]}
        immutable(output/'configs/evaluation.json',suite)
        runner.step('six-model-validation',[str(python),'scripts/eval_suite.py','run','--plan',str(output/'configs/evaluation.json'),
            '--output',str(output/'validation'),'--device','cuda'])
        runner.step('source-aware-quality-report',[str(python),'scripts/report_reading_session.py',
            '--output-root',str(output),'--evaluation',str(output/'validation')])
    if getattr(args,'task','full')=='diagnose':
        return 'diagnostics_passed' if micro()['passed'] else 'micro_quality_failed'
    return branch_flow(micro,repair,dpo,evaluate)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--plan',type=Path,default=ROOT/'configs/quality_session.json')
    ap.add_argument('--task',choices=['full','diagnose'],default='full')
    source=ap.add_mutually_exclusive_group();source.add_argument('--archive',type=Path);source.add_argument('--model-root',type=Path)
    ap.add_argument('--output-root',type=Path,default=ROOT/'outputs/quality-eos-session')
    ap.add_argument('--plan-only',action='store_true');ap.add_argument('--check-only',action='store_true')
    ap.add_argument('--env-dir',default='.venv-cu124');ap.add_argument('--python');ap.add_argument('--setup',choices=['auto','always','never'],default='auto')
    ap.add_argument('--pypi-index',type=https_source,default=os.environ.get('CLOUD_PYPI_INDEX_URL',DEFAULT_PYPI_INDEX))
    ap.add_argument('--torch-index',type=https_source,default=os.environ.get('CLOUD_TORCH_INDEX_URL',DEFAULT_TORCH_INDEX))
    ap.add_argument('--hf-endpoint',type=https_source,default=os.environ.get('HF_ENDPOINT',DEFAULT_HF_ENDPOINT))
    ap.add_argument('--min-free-gb',type=nonnegative_finite,default=12)
    ap.add_argument('--step-timeout-minutes',type=nonnegative_finite,default=90)
    ap.add_argument('--max-session-minutes',type=nonnegative_finite,default=240)
    ap.add_argument('--backup-mode',choices=['full','results'],default='full')
    args=ap.parse_args();plan=validate_plan(json.loads(args.plan.read_text(encoding='utf8')))
    if args.plan_only:print(json.dumps(description(plan,args.task),ensure_ascii=False,indent=2));return 0
    if not args.check_only and not (args.archive or args.model_root):ap.error('Supply --archive verified-model.zip OR --model-root existing/reading-hans-session')
    output=args.output_root.resolve();require(output.is_relative_to(ROOT/'outputs') and output!=ROOT/'outputs','Outputs must stay below project outputs/')
    if args.check_only:output=output/'offline-checks'
    environment=dict(os.environ);sources=configure_sources(environment,args.pypi_index,args.torch_index,args.hf_endpoint)
    environment.update(PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',TOKENIZERS_PARALLELISM='false',PIP_NO_INPUT='1')
    for key in ('TRANSFORMERS_CACHE','HUGGINGFACE_HUB_CACHE'):environment.pop(key,None)
    for key,folder in {'HF_HOME':ROOT/'.cache/huggingface','HF_HUB_CACHE':ROOT/'.cache/huggingface/hub',
        'HF_DATASETS_CACHE':ROOT/'.cache/huggingface/datasets','TMPDIR':ROOT/'.cache/tmp','XDG_CACHE_HOME':ROOT/'.cache',
        'MPLCONFIGDIR':ROOT/'.cache/matplotlib'}.items():
        environment[key]=str(folder)
        if not args.check_only:folder.mkdir(parents=True,exist_ok=True)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:6]
    with termination_signals(),workflow_lock(ROOT/'outputs/.cloud-pipeline.lock'):
        verify_source_bundle(ROOT);ensure_no_manual_training(ROOT)
        contract={'plan':plan,'template':file_sha256(ROOT/'templates/qwen_chat.jinja'),
            'code':{p.name:file_sha256(p) for p in sorted((ROOT/'scripts').glob('*.py'))},
            'source':str((args.archive or args.model_root).resolve()) if args.archive or args.model_root else None}
        if not args.check_only:immutable(output/'session-contract.json',contract)
        prepare_samples(output/'samples',plan['sample_count'])
        runner=BudgetRunner(ROOT,output/'runs'/stamp,environment,args.step_timeout_minutes*60,session_minutes=args.max_session_minutes)
        state={'status':'running','task':args.task,'plan_sha256':digest(plan),'gates':{},'final_test_used':False,'automatic_shutdown':False}
        code=0
        try:
            runner.step('repository',[sys.executable,'scripts/00_check_repo.py'])
            runner.step('offline-tests',[sys.executable,'-m','unittest','discover','-s','tests','-p','test_*.py','-q'])
            if args.check_only:
                state['status']='offline_checks_passed';report(output,state);return 0
            require(os.name=='posix','Full GPU workflow targets Linux; Windows supports --check-only')
            preflight_command=[sys.executable,'scripts/preflight_quality.py','--plan',str(args.plan),'--task',args.task,
                '--backup-mode',args.backup_mode,'--min-free-gb',str(args.min_free_gb),'--output',str(output/'preflight.json'),
                '--session-root',str(output)]
            preflight_command += ['--archive',str(args.archive.resolve())] if args.archive else ['--model-root',str(args.model_root.resolve())]
            runner.step('source-and-capacity-before-install',preflight_command)
            disk_check(ROOT,args.min_free_gb)
            python=setup_python(args,runner,environment,sources)
            checker=subprocess.run([str(python),'-c',"from importlib.metadata import version; assert version('opencc-python-reimplemented')=='0.1.7'"],
                env=environment,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=30)
            if checker.returncode:
                require(args.setup!='never','Pinned OpenCC missing; allow --setup auto to install requirements.reading.txt')
                runner.step('install-reading-checker',[str(python),'-m','pip','install','--timeout','60','--retries','3',
                    '--index-url',sources['pypi_index'],'-r','requirements.reading.txt'])
            runner.step('reading-data-audit',[str(python),'scripts/prepare_reading_zh.py','--audit','--script-audit'])
            with gpu_samples(runner.log_dir/'device-wide-gpu.csv'):
                state['status']=execute(plan,args,runner,python,output,state)
            if state['status'] not in ('completed','diagnostics_passed'):code=2
        except BaseException as exc:
            state.update(status='runtime_or_parity_failed',error=f'{type(exc).__name__}: {exc}');code=3
        finally:
            runner.summary.update(status=state['status'],quality_gates=state['gates']);runner.save_best_effort()
            report(output,state)
            if not args.check_only:
                try:
                    receipt=backups(output,args.backup_mode,stamp);state['backup']=receipt
                    if receipt.get('models_error'):code=4
                except Exception as exc:state['backup_error']=str(exc);code=4
                report(output,state)
            print('[result] '+json.dumps(state,ensure_ascii=False),flush=True)
    return code


if __name__=='__main__':raise SystemExit(main())
