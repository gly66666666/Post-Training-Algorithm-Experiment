#!/usr/bin/env python3
"""Offline reviewed-data validation and conservative fresh-start disk preflight."""
import argparse
import json
from pathlib import Path
import shutil

from data_contracts import ROOT, audit_splits, digest, file_sha256, normalized, read_jsonl, require
from preflight_quality import capacity_budget
from training_runtime import write_json

VERSION = 'reading_zh_reviewed_v3'
SPLITS = {'sft_train.jsonl': ('sft', 3062), 'pref_train.jsonl': ('preference', 1534),
          'sft_validation.jsonl': ('sft', 128), 'pref_validation.jsonl': ('preference', 128),
          'eval_validation.jsonl': ('eval', 256), 'eval_test.jsonl': ('eval', 508)}
EXCLUDED = {1173, 1174, 2115, 3766, 5516}


def audit(plan, root=ROOT):
    root = Path(root)
    require(plan['data_dir'] == 'data/' + VERSION, 'Reviewed data directory differs')
    folder = root / plan['data_dir']
    require(file_sha256(folder / 'manifest.json') == plan['data_manifest_sha256'], 'Reviewed manifest changed')
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    require(manifest['version'] == VERSION and set(manifest['files']) == set(SPLITS), 'Unexpected reviewed manifest')
    splits, ids, ordinals = {}, set(), set()
    for filename, (kind, count) in SPLITS.items():
        meta = manifest['files'][filename]
        require(meta['kind'] == kind and meta['rows'] == count, 'Unexpected split contract: ' + filename)
        require(file_sha256(folder / filename) == meta['sha256'], 'Reviewed file changed: ' + filename)
        rows = read_jsonl(folder / filename, kind)
        require(len(rows) == count, 'Reviewed row count differs: ' + filename)
        splits[filename] = rows
        for row in rows:
            ordinal = row['parent_ordinal']
            require(ordinal not in EXCLUDED and ordinal not in ordinals and row['id'] not in ids, 'Excluded/duplicate record')
            require(row['dataset_version'] == VERSION, 'Mixed dataset versions')
            ordinals.add(ordinal)
            ids.add(row['id'])
            user = next(m['content'] for m in row.get('prompt', row.get('messages')) if m['role'] == 'user')
            instruction, marker, rest = user.partition('\n\n材料：')
            context, question_marker, question = rest.rpartition('\n\n问题：')
            require(marker and question_marker and question.strip() and context.strip(), 'Missing QA boundaries')
            require(row['group_id'] == digest(normalized(context)) and row['prompt_hash'] == digest(normalized(user)), 'QA hash mismatch')
            answers = row['gold_answers']
            require(len(answers) == len(row['gold_answer_starts']) and bool(answers), 'Answer offsets missing')
            for answer, start in zip(answers, row['gold_answer_starts']):
                require(context[start:start + len(answer)] == answer, 'Answer span mismatch')
            if kind == 'sft':
                require(row['messages'][-1]['content'] == answers[0], 'SFT answer mismatch')
            elif kind == 'eval':
                require(row['answers'] == answers, 'Evaluation answers mismatch')
            else:
                require(row['chosen'][0]['content'] == answers[0], 'Chosen answer mismatch')
                rejected, start = row['rejected'][0]['content'], row['rejected_answer_start']
                require(context[start:start + len(rejected)] == rejected, 'Negative span mismatch')
                require(all(normalized(a) not in normalized(rejected) and normalized(rejected) not in normalized(a)
                            for a in answers), 'Negative overlaps correct answer')
    audit_splits(splits)
    return {'status': 'passed', 'data_version': VERSION, 'records': len(ordinals),
            'by_file': {k: len(v) for k, v in splits.items()}, 'source_manifest_sha256': plan['data_manifest_sha256'],
            'hashes_spans_roles_and_split_isolation': True, 'historical_test_generated_or_scored': False,
            'semantic_scope': 'Frozen repaired data; original dual votes and GPT repair verification documented in the dataset manifest'}


def preflight(plan, *, root=ROOT, task='full', backup_mode='full', reserve_gib=12., session_root=None):
    result = audit(plan, root)
    # Conservative allowances, deliberately larger than observed historical 1.5B files.
    source = {'merged_weight_bytes': 4 * 2**30, 'adapter_weight_bytes': 128 * 2**20,
              'restore_bytes': 0, 'restore_remaining_bytes': 0}
    all_files = [p for p in (Path(session_root) / 'training').rglob('*') if p.is_file()] if session_root else []
    stages = {'micro-control', 'micro-eos'} | ({'sft-eos', 'dpo-eos-1', 'dpo-eos-2'} if task == 'full' else set())
    existing = sum(p.stat().st_size for p in all_files if p.relative_to(Path(session_root) / 'training').parts[0] in stages)
    budget = capacity_budget(source, task=task, backup_mode=backup_mode, reserve_gib=reserve_gib,
                             existing_training_bytes=existing, all_training_bytes=sum(p.stat().st_size for p in all_files))
    if plan.get('quality_mode')=='report':
        budget['components_bytes']['oss_readback_verification_allowance']=8*2**30
        budget['required_free_bytes']+=8*2**30
        budget['required_free_gib']=round(budget['required_free_bytes']/2**30,2)
    budget['assumptions'] = ['Conservative fresh Base run: 4 GiB model, 128 MiB adapter allowances.',
                             'Two micro runs plus SFT and two DPO runs for full; no old-model restore.',
                             'Cache/environment allowances count even if already present; no files are deleted.']
    free = shutil.disk_usage(root).free
    return {**result, 'status': 'passed' if free >= budget['required_free_bytes'] else 'insufficient_disk',
            'capacity': budget, 'available_free_gib': round(free / 2**30, 2),
            'environment_installed': False, 'old_model_archive_required': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['audit', 'preflight'])
    parser.add_argument('--plan', type=Path, default=ROOT / 'configs/reviewed_session.json')
    parser.add_argument('--task', choices=['full', 'diagnose'], default='full')
    parser.add_argument('--backup-mode', choices=['full', 'results'], default='full')
    parser.add_argument('--min-free-gb', type=float, default=12.)
    parser.add_argument('--session-root', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding='utf-8'))
    result = audit(plan) if args.action == 'audit' else preflight(plan, task=args.task, backup_mode=args.backup_mode,
                     reserve_gib=args.min_free_gb, session_root=args.session_root)
    if args.output:
        write_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result['status'] == 'passed' else 2


if __name__ == '__main__':
    raise SystemExit(main())
