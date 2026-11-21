"""Predeclared diagnostic splits and quality gates; no training dependencies."""
from collections import Counter
import importlib.util
import json
from pathlib import Path

from data_contracts import ROOT,digest,file_sha256,read_jsonl,require,write_jsonl
from training_runtime import write_json

DATA=ROOT/'data/reading_zh_hans_v2'


def evaluation_module():
    spec=importlib.util.spec_from_file_location('quality_evaluator',ROOT/'scripts/06_eval_mini.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def balanced(rows,count,seed=42):
    require(count>0 and count%2==0,'Diagnostic sample count must be a positive even number')
    result=[]
    for source in ['cmrc2018','drcd']:
        candidates=sorted([r for r in rows if r['source_name']==source],key=lambda r:digest([seed,r['group_id'],r['id']]))
        require(len(candidates)>=count//2,'Not enough rows for source-balanced selection')
        result.extend(candidates[:count//2])
    return result


def prepare_samples(output,count=32,data_dir=DATA):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    data_dir=Path(data_dir)
    selected=balanced(read_jsonl(data_dir/'sft_train.jsonl'),count)
    validation=balanced(read_jsonl(data_dir/'eval_validation.jsonl'),count)
    micro_eval=[{**r,'messages':r['messages'][:-1],'answers':[r['messages'][-1]['content']]} for r in selected]
    groups={r['group_id'] for r in selected}
    require(not groups&{r['group_id'] for r in validation},'Diagnostic training/validation overlap')
    files={'micro_train.jsonl':selected,'micro_eval.jsonl':micro_eval,'probe_validation.jsonl':validation}
    for name,rows in files.items():
        path=output/name
        if path.exists():require(read_jsonl(path)==rows,'Existing diagnostic split changed; use a new output root')
        else:write_jsonl(rows,path)
    result={'seed':42,'rows_per_split':count,'by_source':dict(Counter(r['source_name'] for r in selected)),
        'files':{name:file_sha256(output/name) for name in files},'training_validation_materials_disjoint':True,
        'final_test_read':False,'micro_eval_scope':'Training-example memorization sanity check, not generalization'}
    write_json(output/'samples.json',result);return result


def repetition(text):
    grams=[text[i:i+3] for i in range(max(0,len(text)-2))]
    return 1-len(set(grams))/len(grams) if grams else 0.


def quality_gate(data,predictions,policy):
    """Whole-output EM/F1 plus independent stop, nonempty and repetition criteria."""
    evaluator=evaluation_module();scores=evaluator.scored_rows(data,predictions)
    require(bool(scores),'No predictions to gate')
    mapped={r['id']:r for r in predictions};n=len(scores)
    eos=policy.get('eos_token_id',151645)
    for row in predictions:
        tokens=row.get('generated_token_ids')
        require(isinstance(tokens,list) and tokens and all(type(t) is int and t>=0 for t in tokens),'Raw generated token IDs required by gate')
        require(row.get('output_tokens')==len(tokens),'Output token count mismatch')
        require(row.get('finish_reason')==('stop' if tokens[-1]==eos else 'length'),'Stop reason disagrees with raw EOS token')
        require(len(tokens)<=row.get('token_limit',0),'Output exceeds declared token limit')
    normalized=[evaluator.normalize_answer(mapped[r['id']]['output']) for r in data]
    stats={'n':n,'em_percent':sum(r['em'] for r in scores)/n*100,
        'char_f1_percent':sum(r['char_f1'] for r in scores)/n*100,
        'nonempty_rate':sum(bool(t) for t in normalized)/n,
        'natural_stop_rate':sum(mapped[r['id']].get('finish_reason')=='stop' for r in data)/n,
        'mean_repetition':sum(repetition(t) for t in normalized)/n,
        'unexpected_control_rate':sum(any(t>=policy.get('special_token_floor',151643) and t!=eos
            for t in r['generated_token_ids']) for r in predictions)/n}
    checks={'nonempty':stats['nonempty_rate']>=policy['min_nonempty_rate'],
        'natural_stop':stats['natural_stop_rate']>=policy['min_natural_stop_rate'],
        'em':stats['em_percent']>=policy['min_em_percent'],
        'repetition':stats['mean_repetition']<=policy['max_mean_repetition'],
        'no_unexpected_controls':stats['unexpected_control_rate']<=policy.get('max_unexpected_control_rate',0.)}
    return {'passed':all(checks.values()),'checks':checks,'metrics':stats,'policy':policy,
        'scope':'Predeclared engineering gate, not a claim of generalization or official CMRC score'}


def next_action(micro_gate,sft_gate=None):
    if not micro_gate['passed']:return 'stop_after_micro_gate_and_backup'
    if sft_gate is None:return 'train_repair_sft'
    return 'run_dpo_controls_and_evaluation' if sft_gate['passed'] else 'stop_after_sft_gate_and_backup'


def parity_report(adapter,merged,probability_tolerance=.02,min_matching_rate=.95):
    """Conservative BF16 serialization gate; no relaxed gold-answer postprocessing."""
    require(len(adapter)==len(merged) and bool(adapter),'Parity probe row counts differ')
    left={r['id']:r for r in adapter};right={r['id']:r for r in merged}
    require(len(left)==len(adapter) and len(right)==len(merged) and set(left)==set(right),'Parity IDs differ')
    require(all(left[k]['prompt_hash']==right[k]['prompt_hash'] for k in left),'Parity prompts differ')
    rate=sum(left[k]['generated_token_ids']==right[k]['generated_token_ids'] for k in left)/len(left)
    delta=max(abs(left[k]['eos_probabilities'][0]-right[k]['eos_probabilities'][0]) for k in left)
    return {'passed':rate>=min_matching_rate and delta<=probability_tolerance,'n':len(left),
        'identical_raw_sequence_rate':rate,'maximum_first_step_eos_probability_delta':delta,
        'policy':{'minimum_matching_rate':min_matching_rate,'maximum_probability_delta':probability_tolerance},
        'scope':'Same prompt and greedy decoding; BF16 merge rounding may cause a conservative failure requiring review'}
