#!/usr/bin/env python
"""Offline audit and preparation. Never modifies the six frozen pilot datasets."""
from collections import Counter
import argparse
import csv
import importlib.util
import json
from pathlib import Path
import re
import statistics
import subprocess
import zipfile

from data_contracts import ROOT, audit_splits, digest, file_sha256, normalized, read_jsonl, require, write_jsonl
from training_runtime import write_json


def load_preparer():
    spec = importlib.util.spec_from_file_location('cmrc_preparer', ROOT/'scripts/00_prepare_mini_zh.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def source_index(cache):
    preparer = load_preparer()
    preparer.fetch_sources(cache, offline=True)  # fixed Git blob identities, not filenames alone
    index = {}
    for split in ('train', 'dev'):
        for article in json.loads((cache/f'{split}.json').read_text(encoding='utf-8'))['data']:
            for paragraph in article['paragraphs']:
                for qa in paragraph['qas']:
                    require(qa['id'] not in index, 'Duplicate source question ID')
                    index[qa['id']] = (split, paragraph['context'], qa)
    return index


def parse_prompt(text):
    match = re.fullmatch(r'请根据以下材料回答问题，只输出材料中的最短答案，不要解释。\n\n材料：(.*)\n\n问题：(.*)', text, re.S)
    require(match is not None, 'Unexpected pilot prompt format')
    return match.groups()


def audit(repo=ROOT, cache=None):
    repo = Path(repo); manifest = json.loads((repo/'data/mini_zh/manifest.json').read_text(encoding='utf-8'))
    sources = source_index(Path(cache)) if cache is not None else None
    splits, reviews, counts = {}, [], Counter()
    for filename, spec in manifest['files'].items():
        path = repo/'data/mini_zh'/filename
        require(file_sha256(path) == spec['sha256'], f'Data digest differs: {filename}')
        rows = read_jsonl(path, spec['kind']); require(len(rows)==spec['rows'], 'Dataset count differs')
        splits[filename] = rows
        for row in rows:
            text = row['prompt' if spec['kind']=='preference' else 'messages'][0]['content']
            context, question = parse_prompt(text)
            require(row['group_id']==digest(normalized(context)), 'Paragraph hash differs')
            require(row['prompt_hash']==digest(normalized(text)), 'Prompt hash differs')
            answers = (row['gold_answers'] if spec['kind']=='preference' else
                       row['answers'] if spec['kind']=='eval' else [row['messages'][-1]['content']])
            require(all(answer in context for answer in answers), f'Gold not in paragraph: {row["id"]}')
            counts['records'] += 1
            if sources is not None:
                split, source_context, qa = sources[row['source_question_id']]
                require(split==row['source_split'] and context==source_context and question==qa['question'], 'Source question/context differs')
                valid = {a['text'] for a in qa['answers'] if source_context[a['answer_start']:a['answer_start']+len(a['text'])]==a['text']}
                require(set(answers)<=valid, 'Gold differs from valid source spans')
                counts['source_verified_records'] += 1
            if spec['kind']!='preference': continue
            chosen, rejected = row['chosen'][0]['content'], row['rejected'][0]['content']
            require(chosen in answers and rejected in context, 'Preference span mismatch')
            require(not any(normalized(a) in normalized(rejected) or normalized(rejected) in normalized(a) for a in answers), 'Rejected overlaps a gold alias')
            other_question = ''
            if sources is not None:
                other_split, other_context, other = sources[row['rejected_source_question_id']]
                require(other_context==context and other_split==row['source_split'], 'Negative source is outside paragraph')
                require(any(a['text']==rejected and context[a['answer_start']:a['answer_start']+len(rejected)]==rejected for a in other['answers']), 'Rejected source span differs')
                other_question = other['question']
            flags = []
            ratio = max(len(chosen),len(rejected))/min(len(chosen),len(rejected))
            if ratio>=2: flags.append('length_ratio_ge_2')
            if len(chosen)<=1: flags.append('one_character_gold')
            if len(chosen)>40: flags.append('long_gold')
            if len(answers)>1: flags.append('multiple_gold_aliases')
            if re.search(r'何时|哪一年|多少年|年代|年份',question) and bool(re.search(r'\d',chosen))!=bool(re.search(r'\d',rejected)):
                flags.append('possible_answer_type_shortcut')
            reviews.append({'split':filename,'id':row['id'],'question':question,'chosen':chosen,'rejected':rejected,
                'rejected_source_question':other_question,'gold_answers':json.dumps(answers,ensure_ascii=False),
                'chosen_characters':len(chosen),'rejected_characters':len(rejected),'length_ratio':round(ratio,3),
                'automated_flags':';'.join(flags),'label_origin':row['label_origin'],
                'semantic_review_status':'pending_human_review','review_decision':'','review_notes':'','context':context})
            counts['preference_pairs']+=1
            for flag in flags:counts[flag]+=1
    audit_splits(splits)
    training = [r for r in reviews if r['split']=='pref_train.jsonl']
    result = {'schema_version':1,'scope':'Automated provenance/span/hash/isolation audit; not human semantic preference approval',
        'source_blob_verification':sources is not None,'counts':dict(counts),
        'split_counts':{k:len(v) for k,v in splits.items()},'all_six_data_hashes_unchanged':True,
        'training_preference':{'n':len(training),'chosen_mean_characters':statistics.mean(r['chosen_characters'] for r in training),
            'rejected_mean_characters':statistics.mean(r['rejected_characters'] for r in training),
            'flagged_pairs':sum(bool(r['automated_flags']) for r in training)},
        'semantic_review':'80 rule-labelled pairs exported for review; automatic flags do not invalidate labels',
        'final_test':'48 rows structurally checked only; no predictions, checkpoint selection or tuning'}
    return result, reviews


def bundle(repo, output):
    repo,output=Path(repo),Path(output)
    require(not output.exists(), f'Bundle already exists: {output}; choose a new filename')
    files = [p for name in ('scripts','tests','configs','templates','docs','.github','data/mini_zh','data/mini_zh_ablation','data/reading_zh_hans_v2','experiments','figures','results') for p in (repo/name).rglob('*')
             if p.is_file() and '__pycache__' not in p.parts and p.suffix not in ('.pyc','.log')]
    files += [repo/'README.md',repo/'.gitattributes',repo/'.gitignore',repo/'data/mini_zh.md',repo/'data/toy_sft.jsonl',repo/'data/toy_pref.jsonl']
    files += list(repo.glob('requirements*.txt'))+list(repo.glob('*.sh'))+list(repo.glob('*.cmd'))
    require(all(p.stat().st_size<8*2**20 and not p.is_symlink() for p in files),'Unexpected large/symlink source file')
    output.parent.mkdir(parents=True,exist_ok=True)
    try:
        commit=subprocess.check_output(['git',f'--git-dir={repo/".git"}',f'--work-tree={repo}','rev-parse','HEAD'],text=True,stderr=subprocess.DEVNULL).strip()
    except (OSError,subprocess.SubprocessError):commit='unknown'
    with zipfile.ZipFile(output,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        records=[]
        for path in sorted(set(files)):
            relative=path.relative_to(repo).as_posix()
            archive.write(path,'Post-Training-Algorithm-Experiment/'+relative)
            records.append({'path':relative,'bytes':path.stat().st_size,'sha256':file_sha256(path)})
        archive.writestr('Post-Training-Algorithm-Experiment/SOURCE_BUNDLE_MANIFEST.json',json.dumps({'files':records,'models_included':False,'source_commit':commit},ensure_ascii=False,indent=2))
    with zipfile.ZipFile(output) as archive:require(archive.testzip() is None,'Source bundle CRC failure')
    output.with_suffix(output.suffix+'.sha256').write_text(file_sha256(output)+'  '+output.name+'\n',encoding='ascii')
    return len(records)


def prepare_data_controls(repo=ROOT):
    """Predeclared candidate cleanup vs equal-size answer-swap control, never overwrite data."""
    source=Path(repo)/'data/mini_zh/pref_train.jsonl';rows=read_jsonl(source,'preference')
    suspect=['cmrc2018-TRAIN_2054_QUERY_0','cmrc2018-TRAIN_2663_QUERY_0','cmrc2018-TRAIN_2038_QUERY_1','cmrc2018-TRAIN_2424_QUERY_3']
    require(set(suspect)<={r['id'] for r in rows},'Review IDs no longer match frozen source')
    clean=[r for r in rows if r['id'] not in suspect]
    replacements=sorted(clean,key=lambda r:digest([42,'matched-data-control',r['id']]))[:4]
    replacement_ids={r['id'] for r in replacements}
    control=[r for r in rows if r['id'] not in replacement_ids]
    folder=Path(repo)/'data/mini_zh_ablation';folder.mkdir(parents=True,exist_ok=True)
    files={}
    for name,values in [('pref_filtered60.jsonl',clean),('pref_control60.jsonl',control)]:
        path=folder/name
        if path.exists():require(read_jsonl(path,'preference')==values,'Existing candidate data differs; preserve and inspect it')
        else:write_jsonl(values,path)
        files[name]={'rows':len(values),'sha256':file_sha256(path)}
    manifest={'source_sha256':file_sha256(source),'source_rows':64,'files':files,'excluded_ambiguous_ids':suspect,
        'equal_size_control_excluded_ids':sorted(replacement_ids),'shared_pairs':56,'optimizer_steps_at_effective_batch_4':15,
        'scope':'Assistant context review identified potentially valid/partial/ambiguous negatives. Candidate filtering, not human-approved preferences. Compare two 60-pair sets; do not attribute 60-vs-64 differences solely to quality.',
        'labels':'Original rule_constructed answers preserved; frozen six datasets unchanged'}
    saved=folder/'manifest.json'
    if saved.exists():require(json.loads(saved.read_text(encoding='utf-8'))==manifest,'Existing data-control manifest differs')
    else:write_json(saved,manifest)
    readme=folder/'README.md'
    if not readme.exists():readme.write_text('# 中文偏好数据对照候选\n\n来源：CMRC2018，固定版本与 CC-BY-SA-4.0 许可同 ../mini_zh/。原标注为规则答案交换。\n\n过滤组移除 4 对存在部分正确/时间范围/问法含糊风险的负例；等量对照移除另 4 对，保留这 4 对。两组均 60 对，共享 56 对。筛查是 AI 辅助初审，不宣称人工偏好批准。\n\n精确 ID、数据摘要和限制见 manifest.json；上下文证据见 ../../results/next-session-preparation/assistant-review-notes.md。不得据相同数据上的训练指标直接宣布清洗有效。\n',encoding='utf-8',newline='\n')
    return manifest


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source-cache',type=Path)
    ap.add_argument('--fetch-sources',action='store_true')
    ap.add_argument('--output',type=Path,default=ROOT/'results/next-session-preparation')
    ap.add_argument('--bundle',type=Path)
    ap.add_argument('--prepare-data-controls',action='store_true')
    args=ap.parse_args()
    cache=args.source_cache or ROOT/'data/source_cache/cmrc2018'
    if args.fetch_sources:load_preparer().fetch_sources(cache)
    source_available=all((cache/n).is_file() for n in ('train.json','dev.json','LICENCE','README_CN.md'))
    result,reviews=audit(ROOT,cache if source_available else None)
    args.output.mkdir(parents=True,exist_ok=True)
    write_json(args.output/'data-audit.json',result)
    if args.prepare_data_controls:prepare_data_controls(ROOT)
    # Never overwrite a human's review decisions on subsequent checks.
    review=args.output/'preference-review.csv'
    if not review.exists():
        with review.open('w',encoding='utf-8-sig',newline='') as handle:
            writer=csv.DictWriter(handle,fieldnames=list(reviews[0]));writer.writeheader();writer.writerows(reviews)
    if args.bundle:result['source_bundle_files']=bundle(ROOT,args.bundle)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
