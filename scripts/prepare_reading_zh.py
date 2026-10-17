#!/usr/bin/env python
"""Pinned CMRC + DRCD reading data; conservative automated review, never human approval."""
from collections import Counter
from functools import lru_cache
import argparse
import base64
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import urllib.request

from data_contracts import ROOT, audit_splits, digest, file_sha256, normalized, read_jsonl, require, write_jsonl
from training_runtime import write_json

VERSION = 'reading_zh_hans_v2'
TRANSFORM = {
    'version': 'opencc_tw2s_spans_v1', 'engine': 'opencc-python-reimplemented',
    'engine_version': '0.1.7', 'configuration': 'tw2s', 'target_script': 'Hans',
    'passes': 'Iterate tw2s to a fixed point, at most four passes including stability check; reject non-convergence',
    'scope': 'CMRC and DRCD context/question/all gold/chosen/rejected/review text',
    'span_policy': 'Accept only exact original span and whole-context == converted prefix + converted answer + converted suffix; otherwise reject',
    'source_policy': 'Raw pinned sources untouched; retain source IDs, original offsets and canonical text digests',
    'selection': 'Re-select deterministically after conversion and preference risk review; v1 membership is historical, not a fixed comparison set',
}
DRCD_REVISION = 'b944790de5af02c5fbb7cd9cb1473d27d169eebf'
DRCD_FILES = {
    'train.json': ('DRCD_training.json', '35480d22ed6449adeb1bece5ae27d0889bf8b7af'),
    'dev.json': ('DRCD_dev.json', 'daa42e47130e8d5b907b87e75cecc8fb807fd4f5'),
    'test.json': ('DRCD_test.json', '341eda001e27a375f14e6b40976b2492b925eae2'),
    'README.md': ('README.md', '59f5599b2bebca5d42d77542cbbcdda16937774c'),
}
PLAN = [
    ('pref_train', 'preference', [('cmrc2018', 'train', 512), ('drcd', 'train', 1024)]),
    ('sft_train', 'sft', [('cmrc2018', 'train', 1024), ('drcd', 'train', 2048)]),
    ('pref_validation', 'preference', [('cmrc2018', 'dev', 64), ('drcd', 'dev', 64)]),
    ('sft_validation', 'sft', [('cmrc2018', 'dev', 64), ('drcd', 'dev', 64)]),
    ('eval_validation', 'eval', [('cmrc2018', 'dev', 128), ('drcd', 'dev', 128)]),
    ('eval_test', 'eval', [('cmrc2018', 'dev', 256), ('drcd', 'test', 256)]),
]
POLICY = {
    'version': 'same_context_swap_conservative_v2', 'answer_chars': [2, 24],
    'maximum_length_ratio': 2.0, 'maximum_question_bigram_jaccard': 0.60,
    'maximum_answer_character_overlap': 0.70,
    'ambiguous_question_pattern': r'哪些|哪幾|哪几|分別|分别|各自|包括|包含|以及|之一|或是|或者',
    'label_origin': 'rule_constructed',
    'review_status': 'automated_provenance_span_risk_review_passed',
    'human_reviewed': False,
    'limitations': 'Gold comes from human QA spans; rejected is another QA answer. Rules reduce risk but do not prove semantic invalidity. No human preference approval.',
}


def cmrc_module():
    spec = importlib.util.spec_from_file_location('cmrc_prepare', ROOT/'scripts/00_prepare_mini_zh.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def blob_sha(body):
    return hashlib.sha1(b'blob '+str(len(body)).encode()+b'\0'+body).hexdigest()


def fetch_drcd(cache, offline=False):
    cache = Path(cache); cache.mkdir(parents=True, exist_ok=True); records = {}
    for local, (remote, expected) in DRCD_FILES.items():
        path = cache/local
        url = f'https://raw.githubusercontent.com/DRCKnowledgeTeam/DRCD/{DRCD_REVISION}/{remote}'
        if not path.exists():
            require(not offline, f'Offline DRCD source missing: {path}')
            partial = path.with_name(path.name+'.download')
            curl = shutil.which('curl.exe') or shutil.which('curl')
            print('[download] DRCD '+remote, flush=True)
            if curl:
                api = f'https://api.github.com/repos/DRCKnowledgeTeam/DRCD/git/blobs/{expected}'
                subprocess.run([curl, '--fail', '--location', '--compressed', '--silent', '--show-error', '--connect-timeout', '15',
                                '--max-time', '180', '--retry', '1', '--output', str(partial), api], check=True)
                body = partial.read_bytes()
                if body.lstrip().startswith(b'{'):
                    envelope = json.loads(body)
                    if envelope.get('encoding') == 'base64': partial.write_bytes(base64.b64decode(envelope['content']))
            else:
                with urllib.request.urlopen(url, timeout=120) as response:
                    with partial.open('wb') as output: shutil.copyfileobj(response, output)
            require(blob_sha(partial.read_bytes()) == expected, 'Downloaded DRCD blob differs: '+remote)
            partial.rename(path)
        require(blob_sha(path.read_bytes()) == expected, 'Cached DRCD blob differs: '+remote)
        records[local] = {'url': url, 'revision': DRCD_REVISION, 'git_blob_sha1': expected, 'sha256': file_sha256(path)}
    return records


def make_converter(configuration='tw2s'):
    from importlib.metadata import version
    require(version('opencc-python-reimplemented') == '0.1.7', 'Preparation requires pinned OpenCC 0.1.7')
    from opencc import OpenCC
    convert = OpenCC(configuration).convert
    return lru_cache(maxsize=16384)(lambda text: simplified_fixed_point(text, convert))


def simplified_fixed_point(text, convert):
    for _ in range(4):
        following = convert(text)
        if following == text: return text
        text = following
    raise ValueError('Simplified conversion did not converge within four passes')


def make_fold():
    convert = make_converter()
    return lambda text: normalized(convert(text))


def remap_span(context, answer, start, convert, converted_context=None):
    """Prove the new offset by segment composition; never guess a repeated occurrence."""
    require(isinstance(start, int) and start >= 0 and context[start:start+len(answer)] == answer, 'Original answer span differs')
    whole = convert(context) if converted_context is None else converted_context
    prefix, target, suffix = convert(context[:start]), convert(answer), convert(context[start+len(answer):])
    require(whole == prefix+target+suffix and bool(target), 'Conversion crosses answer boundary; ambiguous span')
    position = len(prefix)
    require(whole[position:position+len(target)] == target, 'Converted answer span differs')
    return target, position


def visible_texts(row):
    """Every model-facing/answer/reviewer text, excluding raw provenance digests."""
    for field in ('messages', 'prompt', 'chosen', 'rejected'):
        for message in row.get(field, []): yield message['content']
    for field in ('answers', 'gold_answers'):
        yield from row.get(field, [])
    if 'rejected_source_question' in row: yield row['rejected_source_question']


def official_holdout_groups(cache, fold):
    groups = set()
    for source, split in [('cmrc2018','dev'),('drcd','dev'),('drcd','test')]:
        for article in json.loads((Path(cache)/source/(split+'.json')).read_text(encoding='utf-8'))['data']:
            groups.update(digest(fold(p['context'])) for p in article['paragraphs'])
    return groups


def answer_kind(text):
    if re.search(r'[0-9零〇一二三四五六七八九十百千萬万億亿]', text): return 'numeric'
    if re.fullmatch(r'[A-Za-z\s.\-]+', text): return 'latin'
    return 'text'


def bigrams(text):
    return {text[i:i+2] for i in range(len(text)-1)}


def review_pair(question, other_question, gold_answers, rejected, fold=normalized):
    """Deterministic rejection reasons. Passing is automated risk review, not human judgment."""
    chosen = gold_answers[0]; c, r = fold(chosen), fold(rejected); flags = []
    if not (2 <= len(chosen) <= 24 and 2 <= len(rejected) <= 24): flags.append('answer_length')
    if not c or not r or any(fold(a) in r or r in fold(a) for a in gold_answers): flags.append('gold_alias_overlap')
    if max(len(c), len(r))/max(1, min(len(c), len(r))) > 2: flags.append('length_imbalance')
    if answer_kind(c) != answer_kind(r): flags.append('answer_type_shortcut')
    if re.search(POLICY['ambiguous_question_pattern'], fold(question)): flags.append('ambiguous_plural_question')
    if c in fold(question) or r in fold(question): flags.append('answer_in_question')
    if re.search(r'[，,。；;！？!?\n]|等等|等人|等地|不詳|不详|未知', chosen+rejected): flags.append('answer_boundary_or_uncertainty')
    overlap = len(set(c)&set(r))/max(1, min(len(set(c)), len(set(r))))
    if overlap > .70: flags.append('possible_answer_alias')
    a, b = bigrams(fold(question)), bigrams(fold(other_question))
    if not a or not b or len(a&b)/len(a|b) > .60: flags.append('similar_questions')
    return sorted(set(flags))


def source_groups(path, source, split, fold, counts, convert=None):
    groups = {}
    for article in json.loads(Path(path).read_text(encoding='utf-8'))['data']:
        for paragraph in article['paragraphs']:
            context = paragraph['context']
            if not (80 <= len(context) <= 700) or len(re.findall(r'[\u4e00-\u9fff]', context)) < len(context)*.30:
                counts['paragraph_length_or_language'] += 1; continue
            qas = []
            for qa in paragraph['qas']:
                if not 3 <= len(qa['question']) <= 120: continue
                answers = []; starts = []
                for answer in qa['answers']:
                    text, start = answer['text'], answer['answer_start']
                    if isinstance(start, int) and 1 <= len(text.strip()) <= 40 and context[start:start+len(text)] == text:
                        if text not in answers: answers.append(text); starts.append(start)
                if not answers: counts['invalid_or_long_answer'] += 1; continue
                qas.append({'qid': qa['id'], 'question': qa['question'], 'answers': answers, 'starts': starts})
            if not qas: continue
            source_context_digest = digest(context)
            if convert:
                converted = convert(context); converted_qas = []
                if converted != context: counts[source+'_converted_contexts'] += 1
                for qa in qas:
                    transformed = []; starts = []; source_starts = []; source_hashes = []
                    for answer, start in zip(qa['answers'], qa['starts']):
                        try: target, position = remap_span(context, answer, start, convert, converted)
                        except ValueError:
                            counts['conversion_boundary_rejected_answers'] += 1; continue
                        if target in transformed:
                            counts['conversion_collapsed_answer_aliases'] += 1; continue
                        transformed.append(target); starts.append(position); source_starts.append(start); source_hashes.append(digest(answer))
                        if position != start: counts['conversion_remapped_offsets'] += 1
                    if not transformed: continue
                    converted_qas.append({'qid':qa['qid'], 'question':convert(qa['question']), 'answers':transformed, 'starts':starts,
                        'source_starts':source_starts, 'source_answer_sha256s':source_hashes,
                        'source_question_sha256':digest(qa['question'])})
                if not converted_qas: continue
                context, qas = converted, converted_qas
                require(all(convert(t)==t for q in qas for t in [context,q['question'],*q['answers']]), 'Conversion is not idempotent')
            gid = digest(fold(context))
            if gid in groups: counts['duplicate_source_paragraph'] += 1; continue
            groups[gid] = {'context': context, 'qas': qas, 'group_id': gid, 'source': source, 'split': split,
                           'article_id': str(article.get('id', article.get('title', ''))), 'source_context_sha256':source_context_digest}
    return groups


def preference(group, fold, counts):
    candidates = []
    for qa in group['qas']:
        for other in group['qas']:
            if qa['qid'] == other['qid']: continue
            flags = review_pair(qa['question'], other['question'], qa['answers'], other['answers'][0], fold)
            for flag in flags: counts[flag] += 1
            if not flags:
                candidates.append((abs(len(qa['answers'][0])-len(other['answers'][0])), str(qa['qid']), str(other['qid']), qa, other))
    if not candidates: return None
    selected = min(candidates, key=lambda value: value[:3])
    return selected[3], selected[4]


def row_for(group, qa, kind, other=None):
    source = group['source']; revision = cmrc_module().REVISION if source == 'cmrc2018' else DRCD_REVISION
    prompt = cmrc_module().prompt(group['context'], qa['question'])
    row = {'id': source+'-'+str(qa['qid']), 'group_id': group['group_id'], 'prompt_hash': digest(normalized(prompt)),
           'source': 'ymcui/cmrc2018' if source == 'cmrc2018' else 'DRCKnowledgeTeam/DRCD',
           'source_name': source, 'source_revision': revision, 'source_split': group['split'],
           'source_question_id': str(qa['qid']), 'source_article_id': group['article_id'],
           'license': 'CC-BY-SA-4.0' if source == 'cmrc2018' else 'CC-BY-SA-3.0',
           'language': 'zh', 'script': 'Hans', 'source_script': 'Hans' if source == 'cmrc2018' else 'Hant',
           'text_transform':TRANSFORM['version'], 'text_transform_sha256':digest(TRANSFORM),
           'source_context_sha256':group['source_context_sha256'], 'source_question_sha256':qa['source_question_sha256'],
           'source_gold_answer_starts':qa['source_starts'], 'source_answer_sha256s':qa['source_answer_sha256s'],
           'category': 'extractive_qa', 'seed': 42, 'gold_answers':qa['answers'], 'gold_answer_starts': qa['starts']}
    messages = [{'role': 'user', 'content': prompt}]
    if kind == 'sft': row['messages'] = messages+[{'role': 'assistant', 'content': qa['answers'][0]}]
    elif kind == 'eval': row.update(messages=messages, answers=qa['answers'], metric='normalized_em,char_f1')
    else:
        row.update(prompt=messages, chosen=[{'role': 'assistant', 'content': qa['answers'][0]}],
                   rejected=[{'role': 'assistant', 'content': other['answers'][0]}], gold_answers=qa['answers'],
                   rejected_source_question_id=str(other['qid']), rejected_source_question=other['question'],
                   rejected_answer_start=other['starts'][0], rejected_source_answer_start=other['source_starts'][0],
                   rejected_source_answer_sha256=other['source_answer_sha256s'][0], label_origin='rule_constructed',
                   label_method=POLICY['version'], review_status=POLICY['review_status'],
                   human_reviewed=False, review_policy_sha256=digest(POLICY))
    return row


def build(destination, cache, offline=False):
    destination, cache = Path(destination), Path(cache)
    require(not destination.exists() or not any(destination.iterdir()), 'Refusing to overwrite an existing data version')
    convert = make_converter(); fold = lambda text: normalized(convert(text)); cmrc = cmrc_module(); counters = Counter()
    sources = {'cmrc2018': cmrc.fetch_sources(cache/'cmrc2018', offline=offline), 'drcd': fetch_drcd(cache/'drcd', offline)}
    pools = {}
    for source, splits in [('cmrc2018', ('train', 'dev')), ('drcd', ('train', 'dev', 'test'))]:
        for split in splits:
            pools[(source, split)] = source_groups(cache/source/(split+'.json'), source, split, fold, counters, convert)
    # Protect all frozen pilot material, including its final test. The expanded version is independent.
    pilot_groups = set()
    for path in (ROOT/'data/mini_zh').glob('*.jsonl'):
        for row in read_jsonl(path):
            text = row.get('messages', row.get('prompt'))[0]['content']
            material = text.split('\n\n材料：', 1)[1].rsplit('\n\n问题：', 1)[0]
            pilot_groups.add(digest(fold(material)))
    # If a normalized paragraph occurs in any official holdout, exclude it from training.
    holdout = official_holdout_groups(cache, fold)
    used = set(pilot_groups); prepared = {}; reviews = []; eligibility = {}
    for key, values in pools.items():
        eligibility['/'.join(key)] = len(values)
    for name, kind, selections in PLAN:
        rows = []
        for source, split, count in selections:
            selected = []
            for group in sorted(pools[(source, split)].values(), key=lambda g: digest([42, g['group_id']])):
                if group['group_id'] in used: continue
                if split == 'train' and group['group_id'] in holdout: continue
                pair = preference(group, fold, counters) if kind == 'preference' else None
                if kind == 'preference' and pair is None: continue
                qa = pair[0] if pair else min(group['qas'], key=lambda q: (len(q['answers'][0]), str(q['qid'])))
                row = row_for(group, qa, kind, pair[1] if pair else None)
                selected.append(row); used.add(group['group_id'])
                if kind == 'preference':
                    reviews.append({'split': name, 'id': row['id'], 'source': row['source'], 'script': row['script'],
                        'question': qa['question'], 'chosen': qa['answers'][0], 'rejected': pair[1]['answers'][0],
                        'rejected_source_question': pair[1]['question'], 'context': group['context'],
                        'automated_review': POLICY['review_status'], 'human_decision': '', 'human_notes': ''})
                if len(selected) == count: break
            require(len(selected) == count, f'Insufficient reviewed groups for {name}/{source}: {len(selected)}/{count}')
            rows += selected
        prepared[name] = rows
    audit_splits(prepared); destination.mkdir(parents=True, exist_ok=True); files = {}
    for name, kind, _ in PLAN:
        path = destination/(name+'.jsonl'); write_jsonl(prepared[name], path); read_jsonl(path, kind)
        files[path.name] = {'rows': len(prepared[name]), 'kind': kind, 'sha256': file_sha256(path),
            'by_source': dict(Counter(row['source_name'] for row in prepared[name]))}
    cmrc_license = (cache/'cmrc2018/LICENCE').read_text(encoding='utf-8')
    drcd_readme = (cache/'drcd/README.md').read_text(encoding='utf-8')
    (destination/'CMRC_LICENSE.txt').write_text(cmrc_license, encoding='utf-8', newline='\n')
    copyright_text='\n'.join(line.rstrip() for line in drcd_readme[drcd_readme.index('## Copyright Notice'):].splitlines())+'\n'
    (destination/'DRCD_COPYRIGHT.md').write_text(copyright_text, encoding='utf-8', newline='\n')
    with (destination/'preference-review.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(reviews[0]), lineterminator='\n'); writer.writeheader()
        for row in reviews:
            writer.writerow({k: "'"+v if isinstance(v, str) and v.startswith(('=', '+', '-', '@')) else v for k, v in row.items()})
    manifest = {'schema_version': 1, 'version': VERSION, 'seed': 42, 'files': files, 'sources': sources,
        'review_policy': POLICY, 'review_policy_sha256': digest(POLICY),
        'text_transform':TRANSFORM, 'text_transform_sha256':digest(TRANSFORM),
        'grouping': 'One QA per paragraph; all model-visible text converted with OpenCC tw2s 0.1.7; group IDs use converted context + NFKC/whitespace/case normalization',
        'pilot_isolation': 'All 296 frozen pilot paragraphs excluded; original datasets not modified',
        'holdout_policy': 'Official dev/test paragraphs excluded from training; CMRC dev split by paragraph into validation/final test; DRCD official test used only for final test',
        'eligible_source_paragraphs': eligibility, 'filter_counts': dict(counters),
        'review_csv_sha256': file_sha256(destination/'preference-review.csv'),
        'licenses': {'cmrc2018': 'CC-BY-SA-4.0', 'drcd': 'CC-BY-SA-3.0'},
        'scope': 'Chinese reading-comprehension data, not general chat alignment; automatic review is not human preference approval'}
    (destination/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    audit(destination, verify_sources=True, cache=cache)
    return manifest


def audit(folder, verify_sources=False, cache=None, verify_script=False):
    folder = Path(folder); manifest = json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
    require(manifest['version'] == VERSION and manifest['review_policy_sha256'] == digest(POLICY), 'Data/review policy version changed')
    require(manifest['review_policy'] == POLICY, 'Review policy content changed')
    require(manifest.get('text_transform') == TRANSFORM and manifest.get('text_transform_sha256') == digest(TRANSFORM), 'Simplified transform policy differs')
    convert = make_converter() if verify_sources or verify_script else None
    fold = (lambda text: normalized(convert(text))) if convert else normalized
    pools = {}; splits = {}; counts = Counter()
    if verify_sources:
        cache = Path(cache); cmrc_module().fetch_sources(cache/'cmrc2018', offline=True); fetch_drcd(cache/'drcd', True)
        for source, split in [('cmrc2018','train'),('cmrc2018','dev'),('drcd','train'),('drcd','dev'),('drcd','test')]:
            pools[(source, split)] = source_groups(cache/source/(split+'.json'), source, split, fold, Counter(), convert)
        holdout=official_holdout_groups(cache, fold)
        pilot=set()
        for path in (ROOT/'data/mini_zh').glob('*.jsonl'):
            for row in read_jsonl(path):
                text=row.get('messages',row.get('prompt'))[0]['content']
                pilot.add(digest(fold(text.split('\n\n材料：',1)[1].rsplit('\n\n问题：',1)[0])))
    require(file_sha256(folder/'preference-review.csv')==manifest['review_csv_sha256'], 'Published review CSV changed; edit a separate copy')
    for name, kind, selections in PLAN:
        path = folder/(name+'.jsonl'); spec = manifest['files'][path.name]
        require(file_sha256(path) == spec['sha256'], 'Frozen reading data changed: '+path.name)
        rows = read_jsonl(path, kind); require(len(rows) == sum(n for _,_,n in selections), 'Reading data count differs')
        require(dict(Counter(r['source_name'] for r in rows)) == spec['by_source'] == {s:n for s,_,n in selections}, 'Source mix differs')
        for row in rows:
            source = row['source_name']; require(row['source_split'] == next(s for n,s,_ in selections if n == source), 'Official split differs')
            require(row['source_revision']==(cmrc_module().REVISION if source=='cmrc2018' else DRCD_REVISION), 'Source revision differs')
            expected = 'CC-BY-SA-4.0' if source == 'cmrc2018' else 'CC-BY-SA-3.0'
            require(row['license'] == expected and row['script'] == 'Hans' and row['source_script'] == ('Hans' if source == 'cmrc2018' else 'Hant'), 'License/script differs')
            text = row['prompt' if kind == 'preference' else 'messages'][0]['content']
            material, question = text.split('\n\n材料：', 1)[1].rsplit('\n\n问题：', 1)
            require(row['prompt_hash'] == digest(normalized(text)), 'Prompt digest differs')
            require(row['group_id'] == digest(normalized(material)), 'Simplified material group digest differs')
            require(row['text_transform']==TRANSFORM['version'] and row['text_transform_sha256']==digest(TRANSFORM), 'Row transform differs')
            require(len(row['gold_answers'])==len(row['gold_answer_starts'])==len(row['source_gold_answer_starts'])==len(row['source_answer_sha256s']), 'Answer provenance lengths differ')
            require(all(material[start:start+len(answer)]==answer for answer,start in zip(row['gold_answers'],row['gold_answer_starts'])), 'Converted gold span differs')
            if convert:
                for value in visible_texts(row):
                    require(convert(value)==value, 'Traditional/unstable text in '+row['id']);counts['simplified_text_fields_verified'] += 1
            answers = row['gold_answers'] if kind == 'preference' else row['answers'] if kind == 'eval' else [row['messages'][-1]['content']]
            require(all(a in row['gold_answers'] for a in answers), 'Gold aliases differ')
            require(all(a in material for a in answers), 'Gold answer not in material')
            if kind == 'preference':
                require(row['label_origin'] == 'rule_constructed' and row['human_reviewed'] is False, 'Misrepresented preference origin')
                require(row['review_status'] == POLICY['review_status'] and row['review_policy_sha256'] == digest(POLICY), 'Review evidence differs')
                require(not review_pair(question, row['rejected_source_question'], answers, row['rejected'][0]['content'], fold), 'Preference no longer passes review')
                require(material[row['rejected_answer_start']:row['rejected_answer_start']+len(row['rejected'][0]['content'])] == row['rejected'][0]['content'], 'Negative span differs')
            if verify_sources:
                require(row['group_id'] not in pilot, 'Frozen pilot material leaked into expanded data')
                require(row['source_split']!='train' or row['group_id'] not in holdout, 'Official holdout material leaked into training')
                group = pools[(source,row['source_split'])][row['group_id']]
                qa = next(q for q in group['qas'] if str(q['qid']) == row['source_question_id'])
                require(group['context'] == material and qa['question'] == question and row['gold_answers'] == qa['answers'], 'Source QA differs')
                for field, value in [('gold_answer_starts',qa['starts']),('source_gold_answer_starts',qa['source_starts']),
                    ('source_answer_sha256s',qa['source_answer_sha256s']),('source_question_sha256',qa['source_question_sha256']),
                    ('source_context_sha256',group['source_context_sha256'])]:
                    require(row[field]==value, 'Converted source provenance differs: '+field)
                if kind == 'preference':
                    other = next(q for q in group['qas'] if str(q['qid']) == row['rejected_source_question_id'])
                    require(other['question'] == row['rejected_source_question'] and row['rejected'][0]['content'] == other['answers'][0], 'Negative source QA differs')
                    require(row['rejected_answer_start']==other['starts'][0] and row['rejected_source_answer_start']==other['source_starts'][0] and
                        row['rejected_source_answer_sha256']==other['source_answer_sha256s'][0], 'Negative converted provenance differs')
                counts['source_verified'] += 1
            counts['records'] += 1
        splits[name] = rows
    expected_reviews = {}
    for split in ('pref_train','pref_validation'):
        for row in splits[split]:
            material, question = row['prompt'][0]['content'].split('\n\n材料：',1)[1].rsplit('\n\n问题：',1)
            expected_reviews[(split,row['id'])] = {'question':question,'context':material,'chosen':row['chosen'][0]['content'],
                'rejected':row['rejected'][0]['content'],'rejected_source_question':row['rejected_source_question'],
                'source':row['source'],'script':'Hans','automated_review':POLICY['review_status'],'human_decision':'','human_notes':''}
    seen_reviews = set()
    with (folder/'preference-review.csv').open(encoding='utf-8-sig',newline='') as handle:
        for record in csv.DictReader(handle):
            key = (record['split'],record['id'])
            require(key in expected_reviews and key not in seen_reviews, 'Missing/duplicate/unknown review row')
            seen_reviews.add(key)
            for field,value in expected_reviews[key].items():
                safe_value = "'"+value if value.startswith(('=','+','-','@')) else value
                require(record[field]==safe_value, 'Review CSV differs from frozen row: '+field)
            if convert:
                for field in ('question','chosen','rejected','rejected_source_question','context'):
                    require(convert(record[field])==record[field], 'Traditional review CSV text');counts['simplified_review_fields_verified'] += 1
    require(seen_reviews==set(expected_reviews), 'Review CSV incomplete')
    audit_splits(splits)
    return {'status': 'passed', 'files': manifest['files'], 'counts': dict(counts), 'full_source_verification': verify_sources,
            'review_scope': POLICY['review_status'], 'human_preference_approval': False,
            'pilot_and_official_holdout_exclusion_verified':verify_sources, 'full_simplified_script_verification':bool(convert),
            'script_standard':'OpenCC tw2s 0.1.7 fixed point; original sources and offsets independently verified when --source-audit'}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out-dir', type=Path, default=ROOT/('data/'+VERSION))
    ap.add_argument('--cache-dir', type=Path, default=ROOT/'data/source_cache')
    ap.add_argument('--audit', action='store_true'); ap.add_argument('--source-audit', action='store_true'); ap.add_argument('--script-audit', action='store_true'); ap.add_argument('--offline', action='store_true')
    args = ap.parse_args()
    result = audit(args.out_dir, args.source_audit, args.cache_dir, args.script_audit) if args.audit else build(args.out_dir,args.cache_dir,args.offline)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
