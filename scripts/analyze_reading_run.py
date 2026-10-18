#!/usr/bin/env python3
"""Recompute real reading-session evidence, scores and diagnostics; no model inference."""
import argparse
from collections import Counter
from datetime import datetime,timezone,timedelta
import csv
import hashlib
import importlib.util
import itertools
import json
import math
from pathlib import Path
import re
import zipfile

from archive_evidence import import_small,signature,verify_archive,write_json
from data_contracts import ROOT,as_preference,digest,file_sha256,read_jsonl,require
from prepare_reading_zh import make_converter

EXPERIMENT='2026-10-17-reading-hans-run'
RUN='20261017-102118-cf7c00'
LABELS=('base','sft','dpo','dpo-lr1e5','dpo-steps768')
STAGES=LABELS[1:]


def load(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def save_csv(path,rows):
    if not rows:return
    def safe(value):
        if isinstance(value,(dict,list)):value=json.dumps(value,ensure_ascii=False)
        if isinstance(value,str) and value.startswith(('=','+','-','@','\t','\r')):return "'"+value
        return value
    with Path(path).open('w',encoding='utf-8-sig',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(dict.fromkeys(k for row in rows for k in row)),lineterminator='\n');writer.writeheader()
        writer.writerows({k:safe(v) for k,v in row.items()} for row in rows)


def scorer():
    spec=importlib.util.spec_from_file_location('reading_run_scorer',ROOT/'scripts/06_eval_mini.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def wilson(successes,n):
    require(n>0 and 0<=successes<=n,'Invalid Wilson counts')
    z=1.959963984540054;p=successes/n;scale=1+z*z/n
    center=(p+z*z/(2*n))/scale;half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/scale
    return [max(0,center-half)*100,min(1,center+half)*100]


def diagnostics(output,answers,normalize):
    text=normalize(output);references=[normalize(a) for a in answers if len(normalize(a))>=2]
    grams=[text[i:i+3] for i in range(max(0,len(text)-2))]
    chars=[c for c in output if not c.isspace()]
    han=lambda c:('\u3400'<=c<='\u9fff' or '\U00020000'<=c<='\U0003134f')
    return {'reference_prefix_ge2':bool(references) and any(text.startswith(a) for a in references),
        'reference_contains_ge2':bool(references) and any(a in text for a in references),
        'reference_ge2_available':bool(references),'repeated_trigram_fraction':1-len(set(grams))/len(grams) if grams else 0,
        'longest_identical_character_run':max((len(list(g)) for _,g in itertools.groupby(output)),default=0),
        'han_fraction_nonspace':sum(han(c) for c in chars)/len(chars) if chars else 0,
        'unicode_replacement_characters':output.count('\ufffd'),'output_characters':len(output)}


def unique_history(history):
    result={};duplicates=0
    for row in history:
        kind='eval' if 'eval_loss' in row else 'train' if 'loss' in row else 'summary'
        key=(kind,row.get('step'))
        if key in result:
            require(result[key]==row,'Conflicting duplicate training metrics');duplicates+=1
        result[key]=row
    return list(result.values()),duplicates


def collect_training(imported,rows_by_name):
    result=[];curves=[];telemetry_rows=[];metadata={}
    for name in STAGES:
        folder=imported/'training'/name
        manifest=load(folder/'run_manifest.json');state=load(folder/'trainer_state.json')
        config=load(folder/'run_config.json');stage=manifest['stage'];effective=manifest['effective_training']
        source=rows_by_name['sft_train' if stage=='sft' else 'pref_train']
        validation=rows_by_name['sft_validation' if stage=='sft' else 'pref_validation']
        if stage=='dpo':source=[as_preference(r) for r in source];validation=[as_preference(r) for r in validation]
        require(digest(source)==manifest['data_sha256'] and digest(validation)==manifest['validation_sha256'],'Training dataset fingerprint differs')
        require(len(source)==manifest['n_samples'],'Training row count differs')
        history=load(folder/'trainer_log_history.json');require(history==state['log_history'],'Trainer history copies differ')
        history,duplicates=unique_history(history)
        train=[r for r in history if 'loss' in r];evaluations=[r for r in history if 'eval_loss' in r]
        calls=[load(p) for p in sorted((folder/'telemetry').glob('*.json'))]
        require(all(c['status']=='complete' for c in calls),'Incomplete training call')
        updates=sum(c['executed_optimizer_steps'] for c in calls)
        require(updates==state['global_step']==state['max_steps'],'Telemetry step accounting differs')
        batch=effective['per_device_train_batch_size']*effective['gradient_accumulation_steps']
        examples=sum(c['processed_examples'] for c in calls)
        require(examples==updates*batch,'Actual rows/effective batch accounting differs')
        require(len({c['final_global_step'] for c in calls})==len(calls),'Duplicate telemetry segment')
        tokens={k:sum(c['tokens'].get(k,0) for c in calls) for k in sorted(set().union(*(set(c['tokens']) for c in calls)))}
        final=evaluations[-1]
        row={'model':name,'stage':stage,'rows':len(source),'effective_batch':batch,'learning_rate':effective['learning_rate'],
            'optimizer_steps':updates,'epochs':state['epoch'],'processed_examples':examples,'resume_nodes':[c['restored_start_global_step'] for c in calls if c['restored_start_global_step']],
            'trainer_outer_call_seconds':sum(c['trainer_call_seconds'] for c in calls),
            'framework_runtime_seconds':sum(c['framework_metrics']['train_runtime'] for c in calls),
            'full_returned_loss_per_update':sum(c['returned_training_step_loss_sum'] for c in calls)/updates,
            'final_framework_reported_train_loss':load(folder/'train_metrics.json')['train_loss'],
            'first_logged_train_loss':train[0]['loss'],'last_logged_train_loss':train[-1]['loss'],
            'first_eval_loss':evaluations[0]['eval_loss'],'last_eval_loss':final['eval_loss'],
            'peak_allocated_gib':max(c['pytorch_peak_allocated_bytes'] for c in calls)/2**30,
            'peak_reserved_gib':max(c['pytorch_peak_reserved_bytes'] for c in calls)/2**30,
            'duplicated_history_rows_removed':duplicates,'last_eval_reward_accuracy':final.get('eval_rewards/accuracies'),
            'last_eval_reward_margin':final.get('eval_rewards/margins'),'last_eval_reward_chosen':final.get('eval_rewards/chosen'),
            'last_eval_reward_rejected':final.get('eval_rewards/rejected'),'last_eval_logp_chosen':final.get('eval_logps/chosen'),
            'last_eval_logp_rejected':final.get('eval_logps/rejected'),'tokens':tokens}
        row['trainer_internal_preparation_residual_seconds']=row['trainer_outer_call_seconds']-row['framework_runtime_seconds']
        if row['last_eval_reward_accuracy'] is not None:
            row['ranking_successes']=round(row['last_eval_reward_accuracy']*len(validation))
            row['ranking_n']=len(validation);row['ranking_wilson_ci95']=wilson(row['ranking_successes'],len(validation))
        for r in history:
            if 'loss' in r or 'eval_loss' in r:curves.append({'model':name,'stage':stage,**r})
        for c in calls:
            telemetry_rows.append({'model':name,'start_step':c['restored_start_global_step'],'final_step':c['final_global_step'],
                'executed_steps':c['executed_optimizer_steps'],'rows':c['processed_examples'],'trainer_outer_seconds':c['trainer_call_seconds'],
                'framework_seconds':c['framework_metrics']['train_runtime'],'started_utc':c['started_utc'],'finished_utc':c['finished_utc']})
        metadata[name]={'peft':manifest['peft'],'effective_training':effective,'template':manifest['template'],
            'data_digest':manifest['data_sha256'],'validation_digest':manifest['validation_sha256'],'versions':manifest['versions'],
            'resume_checkpoint_basename':Path(config['resume_checkpoint']).name if config.get('resume_checkpoint') else None}
        result.append(row)
    return result,curves,telemetry_rows,metadata


def compact_steps(imported):
    original=load(imported/'runs'/RUN/'summary.json');rows=[]
    for step in original['steps']:
        start=datetime.fromisoformat(step['started_utc']);end=datetime.fromisoformat(step['finished_utc'])
        name=step['name']
        category='generation' if name=='fair-generation-suite' else 'report' if name=='source-aware-report' else \
            'training_entries' if name.endswith(('-train','-stop-at-2')) else 'training_checks' if 'validate-step2' in name or 'verify-export' in name else 'setup_and_preflight'
        require(step['status']=='passed' and step['exit_code']==0,'A pipeline step failed')
        rows.append({'step':name,'category':category,'started_utc':step['started_utc'],'finished_utc':step['finished_utc'],'seconds':(end-start).total_seconds()})
    return original,rows


def collect_gpu(path,start):
    samples=[]
    with Path(path).open(encoding='utf-8',newline='') as handle:
        for row in csv.DictReader(handle):
            when=datetime.strptime(row['timestamp'].strip(),'%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=timezone(timedelta(hours=8)))
            samples.append({'elapsed_minutes':(when-start).total_seconds()/60,'used_gib':float(row['memory_used_mib'])/1024,
                'utilization_percent':float(row['utilization_percent']),'power_w':float(row['power_w'])})
    return samples,{'samples':len(samples),'peak_device_used_gib':max(s['used_gib'] for s in samples),
        'mean_sampled_utilization_percent':sum(s['utilization_percent'] for s in samples)/len(samples),
        'scope':'Device-wide ~2s samples during train/eval only; NVIDIA timestamp interpreted as Asia/Shanghai, aligned with UTC step timestamps; not per-process peak allocation'}


def analyze(archive,import_root=None,render=True):
    archive=Path(archive);receipts=ROOT/'outputs/reading-hans-results-verification.json'
    receipt=load(receipts) if receipts.exists() else None
    if not receipt or receipt['signature']!=signature(archive):
        receipt=verify_archive(archive,'results');write_json(receipts,receipt)
    imported=Path(import_root or ROOT/'outputs/imports'/('reading-hans-'+RUN+'-results'))
    if not imported.exists():import_small(archive,imported,receipt)
    # Verify reused small files against the already CRC/SHA-verified original archive.
    for record in receipt['inventory']:
        p=imported/record['path']
        if p.is_file() and record['sha256']:require(file_sha256(p)==record['sha256'],'Imported evidence modified: '+record['path'])
    source=imported/'outputs/reading-hans-session';contract=load(source/'reading_contract.json')
    require(file_sha256(ROOT/'data/reading_zh_hans_v2/manifest.json')==contract['data_manifest_sha256'],'Wrong frozen dataset version')
    rows_by_name={p.stem:read_jsonl(p) for p in sorted((ROOT/'data/reading_zh_hans_v2').glob('*.jsonl'))}
    data=rows_by_name['eval_validation'];eval_plan=load(source/'validation/plan.json');suite=load(source/'validation/suite_contract.json')
    require(suite['data_sha256']==file_sha256(ROOT/eval_plan['data']),'Validation data hash differs')
    evaluation=scorer();convert=make_converter();all_scores={};by_source=[];diagnostic_rows=[];question_rows=[];predictions={};detail={}
    saved=load(source/'validation/summary.json')
    for label in LABELS:
        meta=load(source/'validation'/(label+'.meta.json'))
        require(meta['data_sha256']==suite['data_sha256'] and meta['template']['template_sha256']==suite['template_contract_sha256'],'Evaluation contract differs')
        require(meta['decoding']=={'do_sample':False,'max_new_tokens':64,'max_input_tokens':1536} and meta['seed']==42,'Decoding not comparable')
        require(meta['model']==suite['resolved_models'][label],'Model path identity differs')
        predictions[label]=read_jsonl(source/'validation'/(label+'.jsonl'))
        report=evaluation.score_report(data,predictions[label],42,2000)
        for key in ('em','char_f1','em_ci95','char_f1_ci95'):
            old=saved['models'][label][key];new=report[key]
            require(all(abs(a-b)<1e-10 for a,b in zip(old,new)) if isinstance(old,list) else abs(old-new)<1e-10,'Recomputed score differs')
        all_scores[label]={k:v for k,v in report.items() if k!='per_question'};detail[label]=report['per_question']
        mapped={r['id']:r for r in predictions[label]};local_diagnostics=[]
        for gold,score in zip(data,report['per_question']):
            prediction=mapped[gold['id']];require(prediction['output_tokens']==64 and prediction['finish_reason']=='length','Observed termination differs from investigated all-length issue')
            d=diagnostics(prediction['output'],gold['answers'],evaluation.normalize_answer);local_diagnostics.append(d)
            question=gold['messages'][-1]['content'].rsplit('\n\n问题：',1)[1]
            question_rows.append({'model':label,'id':gold['id'],'source':gold['source_name'],'group_id':gold['group_id'],'question':question,
                'gold_answers':gold['answers'],'output':prediction['output'],'em':score['em'],'char_f1':score['char_f1'],
                'output_tokens':prediction['output_tokens'],'finish_reason':prediction['finish_reason'],
                'non_simplified_output':convert(prediction['output'])!=prediction['output'],**d})
        drow={'model':label,'n':len(data),'reference_ge2_available':sum(d['reference_ge2_available'] for d in local_diagnostics),
            'reference_prefix_ge2_count':sum(d['reference_prefix_ge2'] for d in local_diagnostics),
            'reference_contains_ge2_count':sum(d['reference_contains_ge2'] for d in local_diagnostics),
            'mean_repeated_trigram_fraction':sum(d['repeated_trigram_fraction'] for d in local_diagnostics)/len(data),
            'mean_han_fraction_nonspace':sum(d['han_fraction_nonspace'] for d in local_diagnostics)/len(data),
            'replacement_character_outputs':sum(d['unicode_replacement_characters']>0 for d in local_diagnostics),
            'non_simplified_outputs':sum(convert(r['output'])!=r['output'] for r in predictions[label]),
            'mean_output_characters':report['mean_output_characters'],'length_limit_outputs':report['finish_reasons'].get('length',0),
            'literal_prompt_recopy_prefix_count':sum(r['output'].startswith('请根据以下材料回答问题') for r in predictions[label])}
        diagnostic_rows.append(drow)
        for source_name in ('cmrc2018','drcd'):
            subset=[r for r in data if r['source_name']==source_name];ids={r['id'] for r in subset}
            sub=evaluation.score_report(subset,[r for r in predictions[label] if r['id'] in ids],42,2000)
            by_source.append({'model':label,'source':source_name,'n':len(subset),'em':sub['em'],'char_f1':sub['char_f1'],
                'char_f1_ci95':sub['char_f1_ci95']})
    for label in LABELS[1:]:
        require([r['input_tokens'] for r in predictions[label]]==[r['input_tokens'] for r in predictions['base']],'Input token counts differ across models')
    comparisons=[]
    for left,right in eval_plan['comparisons']:
        delta=[{'group_id':a['group_id'],'char_f1':b['char_f1']-a['char_f1']} for a,b in zip(detail[left],detail[right])]
        row={'left':left,'right':right,'char_f1_delta_points':sum(r['char_f1'] for r in delta)/len(delta)*100,
            'char_f1_ci95':evaluation.bootstrap(delta,'char_f1',42,2000)}
        previous=next(r for r in saved['comparisons'] if r['left']==left and r['right']==right)
        require(abs(row['char_f1_delta_points']-previous['char_f1_delta_points'])<1e-10 and all(abs(a-b)<1e-10 for a,b in zip(row['char_f1_ci95'],previous['char_f1_delta_ci95'])),'Paired CI differs')
        comparisons.append(row)
    training,curves,calls,train_metadata=collect_training(source,rows_by_name)
    run,steps=compact_steps(source);start=datetime.fromisoformat(run['started_utc']);end=datetime.fromisoformat(run['finished_utc'])
    gpu_samples,gpu_stats=collect_gpu(source/'runs'/RUN/'device-wide-gpu.csv',start)
    phase={k:sum(r['seconds'] for r in steps if r['category']==k) for k in sorted({r['category'] for r in steps})}
    generation=[]
    for label in LABELS:
        runtime=load(source/'validation'/(label+'.runtime.json'))
        generation.append({'model':label,'wall_seconds':runtime['wall_seconds'],'peak_allocated_gib':runtime['pytorch_peak_allocated_bytes']/2**30})
    provenance=load(source/'validation/sft.runtime.json')['provenance']
    env_text=(source/'runs'/RUN/'10-cuda-profile.log').read_text(encoding='utf-8');env=json.loads(env_text)
    data_stats={name:{'n':len(rows),'by_source':dict(Counter(r['source_name'] for r in rows))} for name,rows in rows_by_name.items()}
    pref_stats=load(source/'training/dpo/pref_stats.json')
    sft_tokens=next(r for r in training if r['model']=='sft')['tokens']
    model_configs={n:{k:v for k,v in load(source/'training'/n/'merged/config.json').items() if k in
        ('model_type','vocab_size','hidden_size','num_hidden_layers','num_attention_heads','num_key_value_heads','tie_word_embeddings','eos_token_id','pad_token_id','dtype')} for n in STAGES}
    summary={'experiment':EXPERIMENT,'run_id':RUN,'scope':'Real RTX 3090 single-seed validation outputs; engineering passed, generation quality gate failed',
        'results_archive':{k:v for k,v in receipt.items() if k not in ('inventory','signature')},'archive_bytes':receipt['signature']['bytes'],
        'source_bundle_commit':provenance['source_bundle_commit'],'data_manifest_sha256':contract['data_manifest_sha256'],
        'validation_data_sha256':suite['data_sha256'],'validation_n':len(data),'final_test_n':512,'final_test_executed':False,
        'environment':{k:env[k] for k in ('python','versions','cuda_runtime','gpu','memory_gib','bf16_backward')},
        'driver':provenance['gpu_inventory'].rsplit(',',1)[-1].strip(),'model':contract['plan']['base_model'],
        'model_revision':contract['plan']['base_revision'],'model_configs':model_configs,'data':data_stats,'preferences':pref_stats,
        'all_metric_and_ci_recomputations_match':True,'scores':all_scores,'by_source':by_source,'comparisons':comparisons,
        'diagnostics':diagnostic_rows,'diagnostic_limit':'Reference prefix/containment use gold answers and are diagnostic only, not deployable accuracy or official metrics; minimum reference length=2 normalized characters',
        'training':training,'training_metadata':train_metadata,'calls':calls,'steps':steps,'phase_seconds':phase,
        'started_utc':start.isoformat(),'training_and_eval_finished_utc':end.isoformat(),'known_run_seconds_before_backup':(end-start).total_seconds(),
        'backup_created_utc':receipt.get('manifest_created_utc'),'backup_summary_status':'training_evaluation_passed: snapshot taken before full-backup/final-passed update',
        'generation':generation,'gpu_statistics':gpu_stats,'sft_supervised_tokens':sft_tokens['sft_supervised_tokens'],
        'sft_actual_input_tokens':sft_tokens['attention_mask_nonpad_tokens'],
        'sft_supervision_ratio':sft_tokens['sft_supervised_tokens']/sft_tokens['attention_mask_nonpad_tokens'],
        'em_zero_hit_wilson_ci95':wilson(0,len(data)),'model_archive_status':'pending; lightweight evidence cannot independently rehash model tensors',
        'limitations':['One random seed, custom character F1/EM, validation only; final test remains unused',
            'All 1280 generations reached max_new_tokens=64; raw generated token IDs/logits were not saved, exact stopping cause is not established',
            'Rule-constructed swapped negatives are not human preferences; pairwise reward accuracy is not free-generation QA accuracy',
            'Bootstrap CIs are exploratory and not adjusted for multiple comparisons; all-zero EM bootstrap interval is degenerate',
            'Trainer outer call duration includes reference preprocessing; process-wide/device-wide memory and pure Trainer metrics have different scopes',
            'No invoice or current instance hourly rate supplied; cost is rate times measured-duration lower bound, not a bill']}
    output=ROOT/'results'/EXPERIMENT;output.mkdir(parents=True,exist_ok=True)
    identity={'run_id':RUN,'data_manifest_sha256':contract['data_manifest_sha256'], 'merged_weight_sha256':{n:load(source/'validation'/(n+'.meta.json'))['weights']['model.safetensors'] for n in STAGES}}
    identity['tokenizer_sha256']=load(source/'validation/sft.meta.json')['weights']['tokenizer.json']
    write_json(output/'model-identity-contract.json',identity)
    token_audit_path=output/'reference-token-lengths.json'
    if token_audit_path.exists():
        token_audit=load(token_audit_path)
        require(token_audit['tokenizer_sha256']==identity['tokenizer_sha256'],'Reference-length tokenizer differs')
        require(all(file_sha256(ROOT/'data/reading_zh_hans_v2'/(k+'.jsonl'))==v for k,v in token_audit['data_file_sha256s'].items()),'Reference-length data differs')
        summary['reference_token_lengths']=token_audit
    watch_path=ROOT/'outputs/reading-hans-model-watch-state.json'
    if watch_path.exists():
        watch=load(watch_path)
        if watch.get('status')=='verified' and Path(watch['path']).is_file() and signature(watch['path'])==watch['signature']:
            from inspect_reading_models import inspect
            model_evidence=inspect(watch['path'],load(watch['verification_receipt']),identity)
            summary['model_archive_status']='verified: full CRC/member SHA, evaluated merged hashes and final adapter/checkpoint matched; headers only, no inference'
            summary['model_verification']=model_evidence
            write_json(output/'model-verification.json',model_evidence)
            failure_path=output/'model-download-check.json'
            if failure_path.exists():
                history=load(failure_path);history['historical_record']=True
                history['resolution']={'status':'verified','verified_utc':model_evidence['verified_utc'],'archive_sha256':model_evidence['archive_sha256']}
                write_json(failure_path,history);summary['model_download_history']=history
        elif watch.get('status')=='integrity_failed' and Path(watch['path']).is_file() and signature(watch['path'])==watch['signature']:
            failure={'status':'integrity_failed','observed_utc':watch['observed_utc'],
                'archive_bytes':watch['signature']['bytes'],'central_directory_members':watch.get('central_directory_members'),
                'stable_seconds':watch.get('stable_seconds'),'reason':watch['reason'],
                'full_crc_and_member_sha256':False,'model_headers_inspected':False,
                'original_download_preserved':True,'retry_when_signature_changes':True}
            summary['model_archive_status']='integrity_failed: full ZIP CRC did not pass; do not use as a complete checkpoint backup'
            summary['model_download_check']=failure
            write_json(output/'model-download-check.json',failure)
    write_json(output/'summary.json',summary)
    save_csv(output/'quality.csv',[{'model':label,**{k:v for k,v in r.items() if k not in ('finish_reasons',)}} for label,r in all_scores.items()])
    save_csv(output/'quality-by-source.csv',by_source);save_csv(output/'paired-comparisons.csv',comparisons)
    save_csv(output/'generation-diagnostics.csv',diagnostic_rows);save_csv(output/'per-question.csv',question_rows)
    save_csv(output/'training.csv',training);save_csv(output/'trainer-calls.csv',calls);save_csv(output/'timeline.csv',steps)
    save_csv(output/'gpu-samples.csv',gpu_samples)
    write_json(output/'training-curves.json',curves)
    write_json(output/'verification.json',{'results_full_crc_and_manifest_sha':True,'members':receipt['zip_members'],
        'results_archive_sha256':receipt['archive_sha256'],'all_imported_evidence_hashes_checked':True,
        'training_canonical_row_digests_match':True,'final_step_and_sample_accounting_match':True,
        'generation_data_template_seed_decoding_match':True,'all_scores_and_grouped_cis_recomputed_and_matched':True,
        'model_archive_independent_verification':'model_verification' in summary,'model_quality_acceptance':False})
    if render:
        from render_reading_analysis import render_report
        render_report(summary,curves,question_rows,rows_by_name,gpu_samples)
    return summary


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--archive',type=Path,required=True)
    ap.add_argument('--import-root',type=Path);ap.add_argument('--no-render',action='store_true');a=ap.parse_args()
    result=analyze(a.archive,a.import_root,not a.no_render)
    print(json.dumps({'scores':{k:v['char_f1'] for k,v in result['scores'].items()},'diagnostics':result['diagnostics'],
        'known_runtime_minutes':result['known_run_seconds_before_backup']/60,'gpu':result['environment']['gpu']},ensure_ascii=False,indent=2))
