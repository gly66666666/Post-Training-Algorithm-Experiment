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
from backup_transfer import Publisher, monitor_ready
from memory_runtime import train_with_memory_recovery

REVIEWED_DATA='data/reading_zh_reviewed_v3'


def fresh_restart(plan):
    return plan['data_dir']==REVIEWED_DATA


class QualityFailure(RuntimeError):pass


def branch_flow(micro,repair,dpo,evaluate,quality_mode='strict'):
    """Single authoritative failure branch, also exercised with fake actions in unit tests."""
    gate=micro()
    micro_passed=gate['passed']
    if not micro_passed and quality_mode=='strict':return 'micro_quality_failed'
    gate=repair()
    sft_passed=gate['passed']
    if not sft_passed and quality_mode=='strict':return 'sft_quality_failed'
    dpo();evaluate()
    return 'completed' if micro_passed and sft_passed else 'completed_with_quality_warnings'


def validate_plan(plan):
    require(plan.get('quality_mode','strict') in ('strict','report'),'Invalid quality mode')
    if plan.get('memory_profile'):
        memory=plan['memory_profile']
        require(memory['name']=='16gb_batch1_v1' and memory['cpu_activation_offload_on_oom'] is True,'Unexpected memory profile')
        require([(memory[k]['batch_size'],memory[k]['gradient_accumulation_steps']) for k in ('micro','sft','dpo')]
                ==[(1,4),(1,8),(1,4)],'Low-memory effective batch changed')
    require(plan['schema_version']==1 and plan['data_dir'] in ('data/reading_zh_hans_v2',REVIEWED_DATA),'Unexpected quality plan')
    require(file_sha256(ROOT/plan['data_dir']/'manifest.json')==plan['data_manifest_sha256'],'Frozen data manifest changed')
    require(plan['seed']==42 and plan['sample_count']==32 and plan['base_revision']=='8faed761d45a263340a0528343f099c05c9a4323','Unexpected diagnostic identity')
    if fresh_restart(plan):require(plan['base_model']=='Qwen/Qwen2.5-1.5B','Reviewed restart requires the fixed Base model')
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
    if fresh_restart(plan):
        flow=['reviewed_data_hash_span_and_disk_preflight','environment_reuse_once','resumable_sha_verified_base_download','fixed_base_token_probe',
            '32_train_rows_base_lora_control_vs_eos_row','micro_quality_gate',
            '3062_row_fresh_base_sft','32_validation_rows_quality_gate','two_1534_pair_dpo_controls',
            'four_model_256_question_validation','per_stage_backups_and_automatic_local_delivery']
        if plan.get('micro_policy_version'):flow[7]='256_validation_rows_quality_gate'
        if plan.get('quality_mode')=='report':flow[-1]='per_stage_verified_oss_delivery_cloud_supervisor'
    return {'task':task,'flow':flow if task=='full' else flow[:6]+['backup'],
        'failure_branches':{'micro':'record score and continue' if plan.get('quality_mode')=='report' else 'skip full SFT, DPO and 256-question suite; save evidence/backups',
            'sft':'record score and continue' if plan.get('quality_mode')=='report' else 'skip DPO and suite; save evidence/backups',
            'parity_or_runtime':'stop child, preserve partial state/backups'},
        'plan':plan,'not_executed_by_plan_only':True,'final_512_questions_used':False,'historical_test_generated':False,
        'data_version':Path(plan['data_dir']).name,'fresh_base_start':fresh_restart(plan),'automatic_shutdown':False,
        'memory_profile':plan.get('memory_profile'),'recommended_disk_gb':120,
        'recommended_gpu':('One >=16 GiB GPU with batch=1 and bounded CPU offload recovery' if plan.get('memory_profile')
                           else 'One >=24 GiB GPU; actual availability checked before training')}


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
    fresh=fresh_restart(plan)
    publisher=getattr(args,'publisher',None)
    restored=output/'source-models.json'
    if fresh:
        source={'sft':plan['base_model']}
        immutable(restored,{'fresh_base_start':True,'model':plan['base_model'],'revision':plan['base_revision']})
    else:
        command=[str(python),'scripts/quality_session.py','--output',str(restored)]
        if args.archive:command+=['--archive',str(args.archive.resolve()),'--destination',str(output/'restored'),
            '--receipt',str(output/'source-archive-verification.json')]
        else:command+=['--model-root',str(args.model_root.resolve())]
        runner.step('verify-restore-source-models',command)
        source=json.loads(restored.read_text(encoding='utf8'))
    validation=output/'samples/probe_validation.jsonl'
    if publisher:publisher.activity('probe-base')
    base_probe=probe(python,runner,output,'base',plan['base_model'],validation,'32,64,128',revision=plan['base_revision'])
    if publisher:publisher.diagnostics('base-probe')
    if not fresh:
        sft_probe=probe(python,runner,output,'old-sft',source['sft'],validation,'32,64,128')
        probe(python,runner,output,'old-dpo',source['dpo'],validation,'32,64,128')
        adapter_probe=probe(python,runner,output,'old-sft-adapter',plan['base_model'],validation,'64',
            adapter=source['sft_adapter'],revision=plan['base_revision'])
        parity=parity_report(read_jsonl(adapter_probe/'predictions-64.jsonl'),read_jsonl(sft_probe/'predictions-64.jsonl'))
        write_json(output/'gates/old-sft-parity.json',parity)
        if not parity['passed']:raise QualityFailure('Old SFT adapter/merged parity gate failed; inspect raw tokens and starting weights')
    micro_eval=output/'samples/micro_eval.jsonl'

    def trained(name,stage,model,steps,lr,*,fixed=False,micro=False):
        if publisher:publisher.activity('training-'+name)
        training_config(output,name,stage,model,plan,fixed=fixed,micro=micro,learning_rate=lr,
            revision=plan['base_revision'] if fresh and str(model)==plan['base_model'] else None)
        action=lambda:train_job({'name':name,'stage':stage,'steps':steps,'resume_smoke':not micro},output,python,runner,args.min_free_gb)
        train_with_memory_recovery(action,output/'training'/name,output/(name+'-process.json'),
                                   runner.environment if plan.get('memory_profile') else {},plan.get('memory_profile'))
        if publisher:
            write_json(output/'training'/name/'export_verified.json',
                {'verified':True,'optimizer_steps':steps,'verified_by':'cloud_checks.py export after train_job'})
            publisher.diagnostics(name+'-trained')
            publisher.stage_model(name)
        return output/'training'/name/'merged'

    def gate(name,model,data,policy):
        if publisher:publisher.activity('checking-'+name)
        folder=probe(python,runner,output,name,model,data)
        value=quality_gate(read_jsonl(data,'eval'),read_jsonl(folder/'predictions-64.jsonl'),policy)
        if name=='micro-eos-train' and plan.get('micro_target'):
            value['target']=quality_gate(read_jsonl(data,'eval'),read_jsonl(folder/'predictions-64.jsonl'),plan['micro_target'])
        state['gates'][name]=value;write_json(output/'gates'/(name+'.json'),value);report(output,state)
        if publisher:publisher.diagnostics(name)
        return value

    def micro():
        if not plan.get('micro_eos_only',False):
            control=trained('micro-control','sft',source['sft'],plan['micro_steps'],plan['micro_learning_rate'],micro=True)
            gate('micro-control-train',control,micro_eval,plan['micro_gate'])
        repaired=trained('micro-eos','sft',source['sft'],plan['micro_steps'],plan['micro_learning_rate'],fixed=True,micro=True)
        # Gate whole-output memorization on exactly the 32 training questions.
        return gate('micro-eos-train',repaired,micro_eval,plan['micro_gate'])

    def repair():
        model=trained('sft-eos','sft',source['sft'],plan['repair_steps'],plan['repair_learning_rate'],fixed=True)
        # A new independent full continuation; not initialized from the overfitted micro model.
        parity_adapter=probe(python,runner,output,'repaired-sft-adapter',source['sft'],validation,
            adapter=output/'training/sft-eos/adapter',revision=plan['base_revision'] if fresh else None)
        parity_merged=probe(python,runner,output,'repaired-sft',model,validation)
        check=parity_report(read_jsonl(parity_adapter/'predictions-64.jsonl'),read_jsonl(parity_merged/'predictions-64.jsonl'))
        write_json(output/'gates/repaired-sft-parity.json',check)
        if not check['passed']:
            review_path=output/'gates/parity-review.json'
            approved=False
            if review_path.is_file():
                review=json.loads(review_path.read_text(encoding='utf8'))
                # The original failed gate is left untouched on disk. A bound manual
                # review may allow the flow to continue, but the 0.95 threshold is
                # never edited and the raw metrics stay visible in the gate file.
                if (review.get('decision')=='reviewed_false_positive_proceed'
                        and review.get('parity_fingerprint')==digest(check)
                        and isinstance(review.get('approved_by'),str) and review['approved_by']
                        and check['maximum_first_step_eos_probability_delta']<=0.02):
                    approved=True
                    print('[复核放行] parity 原始失败记录完整保留；依据 parity-review.json 复核凭据继续；复核人='+review['approved_by'],flush=True)
            if not approved:raise QualityFailure('Repaired SFT adapter/merged parity failed')
        # A single-row probe is capped at 32 rows; the 256-row eval_validation
        # exceeds that probe limit. This gate uses the disjoint 32-row probe split;
        # the 256-question generalization result is produced later by evaluate().
        return gate('sft-eos-validation',model,validation,plan['validation_gate'])

    def dpo():
        for index,lr in enumerate(plan['dpo_learning_rates'],1):
            model=trained('dpo-eos-'+str(index),'dpo',output/'training/sft-eos/merged',plan['dpo_steps'],lr)
            gate('dpo-eos-'+str(index)+'-validation',model,validation,plan['validation_gate'])

    def evaluate():
        models=[{'label':'base','model':plan['base_model'],'revision':plan['base_revision'],'remote':True}]
        if not fresh:models += [{'label':'old-sft','model':source['sft'],'remote':False},{'label':'old-dpo','model':source['dpo'],'remote':False}]
        models += [{'label':name,'model':str(output/'training'/name/'merged'),'remote':False} for name in ('sft-eos','dpo-eos-1','dpo-eos-2')]
        suite={'schema_version':1,'split':'validation','seed':42,'max_new_tokens':64,'max_input_tokens':1536,'bootstrap':2000,
            'experiment_context':'reviewed_restart' if fresh else 'eos_repair','data_version':Path(plan['data_dir']).name,
            'data':plan['data_dir']+'/eval_validation.jsonl','models':models,
            'comparisons':[['base' if fresh else 'old-sft','sft-eos'],['sft-eos','dpo-eos-1'],['sft-eos','dpo-eos-2']]}
        immutable(output/'configs/evaluation.json',suite)
        runner.step('four-model-validation' if fresh else 'six-model-validation',[str(python),'scripts/eval_suite.py','run','--plan',str(output/'configs/evaluation.json'),
            '--output',str(output/'validation'),'--device','cuda'])
        runner.step('source-aware-quality-report',[str(python),'scripts/report_reading_session.py',
            '--output-root',str(output),'--evaluation',str(output/'validation')])
    if getattr(args,'task','full')=='diagnose':
        return 'diagnostics_passed' if micro()['passed'] else 'micro_quality_failed'
    result=branch_flow(micro,repair,dpo,evaluate,plan.get('quality_mode','strict'))
    if result=='completed' and plan.get('quality_mode')=='report' and any(
            not value['passed'] for name,value in state['gates'].items() if name!='micro-control-train'):
        result='completed_with_quality_warnings'
    return result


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
    ap.add_argument('--session-id')
    ap.add_argument('--cache-root',type=Path,default=ROOT/'.cache')
    ap.add_argument('--allow-unmanaged',action='store_true',help='Explicitly run without the local auto-download companion')
    ap.add_argument('--download-workers',type=int,choices=range(1,5),default=2)
    args=ap.parse_args();plan=validate_plan(json.loads(args.plan.read_text(encoding='utf8')))
    args.adaptive_packages=plan.get('quality_mode')=='report'
    args.pin_small_training_stack=bool(plan.get('memory_profile'))
    if args.plan_only:print(json.dumps(description(plan,args.task),ensure_ascii=False,indent=2));return 0
    fresh=fresh_restart(plan)
    if fresh and (args.archive or args.model_root):ap.error('Reviewed restart starts at fixed Base; omit old-model --archive/--model-root')
    if not fresh and not args.check_only and not (args.archive or args.model_root):ap.error('Supply --archive verified-model.zip OR --model-root existing/reading-hans-session')
    output=args.output_root.resolve();require(output.is_relative_to(ROOT/'outputs') and output!=ROOT/'outputs','Outputs must stay below project outputs/')
    if args.check_only:output=output/'offline-checks'
    environment=dict(os.environ);sources=configure_sources(environment,args.pypi_index,args.torch_index,args.hf_endpoint)
    environment.update(PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',TOKENIZERS_PARALLELISM='false',PIP_NO_INPUT='1')
    if plan.get('memory_profile'):
        environment.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')
    for key in ('TRANSFORMERS_CACHE','HUGGINGFACE_HUB_CACHE'):environment.pop(key,None)
    cache=args.cache_root.resolve()
    for key,folder in {'HF_HOME':cache/'huggingface','HF_HUB_CACHE':cache/'huggingface/hub',
        'HF_DATASETS_CACHE':cache/'huggingface/datasets','TMPDIR':cache/'tmp','XDG_CACHE_HOME':cache,
        'MPLCONFIGDIR':cache/'matplotlib'}.items():
        environment[key]=str(folder)
        if not args.check_only:folder.mkdir(parents=True,exist_ok=True)
    if args.adaptive_packages:
        environment.update(PIP_CACHE_DIR=str(cache/'pip'),PIP_RESUME_RETRIES='20')
    stamp=datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:6]
    with termination_signals(),workflow_lock(ROOT/'outputs/.cloud-pipeline.lock'):
        verify_source_bundle(ROOT);ensure_no_manual_training(ROOT)
        contract={'plan':plan,'template':file_sha256(ROOT/'templates/qwen_chat.jinja'),
            'code':{p.name:file_sha256(p) for p in sorted((ROOT/'scripts').glob('*.py'))},
            'source':str((args.archive or args.model_root).resolve()) if args.archive or args.model_root else None}
        if not args.check_only:immutable(output/'session-contract.json',contract)
        if fresh and not args.check_only:
            require(args.allow_unmanaged or (args.session_id and monitor_ready(output,args.session_id)),
                'Local auto-download companion is not connected. Start from start_cloud_with_download.cmd; --allow-unmanaged is explicit manual mode.')
            args.publisher=Publisher(ROOT,output,args.session_id,args.backup_mode)
        prepare_samples(output/'samples',plan['sample_count'],ROOT/plan['data_dir'])
        runner=BudgetRunner(ROOT,output/'runs'/stamp,environment,args.step_timeout_minutes*60,session_minutes=args.max_session_minutes)
        state={'status':'running','task':args.task,'plan_sha256':digest(plan),'gates':{},'final_test_used':False,'automatic_shutdown':False,
            'data_version':Path(plan['data_dir']).name,'fresh_base_start':fresh,'quality_mode':plan.get('quality_mode','strict')}
        code=0
        try:
            if fresh:
                runner.step('reviewed-data-audit',[sys.executable,'scripts/reviewed_cloud.py','audit','--plan',str(args.plan)])
            else:runner.step('repository',[sys.executable,'scripts/00_check_repo.py'])
            runner.step('offline-tests',[sys.executable,'-m','unittest','discover','-s','tests','-p','test_reviewed_cloud.py' if fresh else 'test_*.py','-q'])
            if args.check_only:
                state['status']='offline_checks_passed';report(output,state);return 0
            require(os.name=='posix','Full GPU workflow targets Linux; Windows supports --check-only')
            preflight_command=[sys.executable,'scripts/reviewed_cloud.py' if fresh else 'scripts/preflight_quality.py']
            if fresh:preflight_command+=['preflight']
            preflight_command+=['--plan',str(args.plan),'--task',args.task,
                '--backup-mode',args.backup_mode,'--min-free-gb',str(args.min_free_gb),'--output',str(output/'preflight.json'),
                '--session-root',str(output)]
            if not fresh:preflight_command += ['--archive',str(args.archive.resolve())] if args.archive else ['--model-root',str(args.model_root.resolve())]
            runner.step('source-and-capacity-before-install',preflight_command)
            disk_check(ROOT,args.min_free_gb)
            if getattr(args,'publisher',None):args.publisher.activity('environment-setup')
            python=setup_python(args,runner,environment,sources)
            if fresh:
                if getattr(args,'publisher',None):args.publisher.activity('model-download')
                runner.step('resumable-verified-base-download',[str(python),'scripts/model_download.py','--cache',
                    str(cache/'huggingface/hub'),'--workers',str(args.download_workers),'--endpoint',args.hf_endpoint])
                environment.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
            if not fresh:runner.step('reading-data-audit',[str(python),'scripts/prepare_reading_zh.py','--audit','--script-audit'])
            else:runner.step('reviewed-data-token-check',[str(python),'scripts/reading_checks.py','tokens','--plan',str(args.plan),
                '--output',str(output/'all-data-token-report.json')])
            with gpu_samples(runner.log_dir/'device-wide-gpu.csv'):
                state['status']=execute(plan,args,runner,python,output,state)
            if state['status'] not in ('completed','completed_with_quality_warnings','diagnostics_passed'):code=2
        except BaseException as exc:
            state.update(status='runtime_or_parity_failed',error=f'{type(exc).__name__}: {exc}');code=3
        finally:
            runner.summary.update(status=state['status'],quality_gates=state['gates']);runner.save_best_effort()
            report(output,state)
            if not args.check_only:
                try:
                    receipt=args.publisher.finish(state['status']) if getattr(args,'publisher',None) else backups(output,args.backup_mode,stamp,data_dir=ROOT/plan['data_dir'],fresh=fresh)
                    state['backup']=receipt
                    if receipt.get('models_error'):code=4
                except Exception as exc:state['backup_error']=str(exc);code=4
                report(output,state)
            print('[result] '+json.dumps(state,ensure_ascii=False),flush=True)
    return code


if __name__=='__main__':raise SystemExit(main())
