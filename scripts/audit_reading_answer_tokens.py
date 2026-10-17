#!/usr/bin/env python3
"""Measure reference-answer budgets with the actual archived tokenizer; no model load."""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import zipfile

from archive_evidence import readonly_without_writer,signature,write_json,require
from data_contracts import ROOT,file_sha256,read_jsonl

EXPERIMENT='2026-10-17-reading-hans-run'
SPLITS=('sft_train','sft_validation','eval_validation')


def measure(groups,tokenizer,budget=64):
    require(bool(groups) and all(groups) and budget>0,'Empty references or invalid budget')
    lengths=[[len(tokenizer.encode(a,add_special_tokens=False).ids) for a in answers] for answers in groups]
    with_eos=[[len(tokenizer.encode(a+'<|im_end|>',add_special_tokens=False).ids) for a in answers] for answers in groups]
    flat=[n for group in lengths for n in group];terminated=[n for group in with_eos for n in group]
    require(all(b==a+1 for x,y in zip(lengths,with_eos) for a,b in zip(x,y)),'EOS does not add exactly one token')
    return {'rows':len(groups),'answer_aliases':len(flat),'max_answer_tokens':max(flat),
        'max_answer_plus_eos_tokens':max(terminated),'rows_with_no_reference_fitting_64_including_eos':sum(min(g)>budget for g in with_eos),
        'all_reference_aliases_fit_64_including_eos':all(n<=budget for n in terminated),'mean_answer_tokens':sum(flat)/len(flat)}


def audit(archive):
    from tokenizers import Tokenizer
    archive=Path(archive);receipt=json.loads((ROOT/'outputs/reading-hans-results-verification.json').read_text(encoding='utf8'))
    require(receipt['kind']=='results' and receipt['full_crc_and_member_sha256'] and signature(archive)==receipt['signature'],'Verify results ZIP first')
    name='outputs/reading-hans-session/training/sft/merged/tokenizer.json'
    expected=next(r['sha256'] for r in receipt['inventory'] if r['path']==name)
    with readonly_without_writer(archive) as stream,zipfile.ZipFile(stream) as z:raw=z.read(name)
    require(hashlib.sha256(raw).hexdigest()==expected and signature(archive)==receipt['signature'],'Tokenizer/source differs')
    tokenizer=Tokenizer.from_str(raw.decode('utf8'));tokenizer.no_truncation();tokenizer.no_padding()
    require(tokenizer.token_to_id('<|im_end|>')==151645,'EOS token identity differs')
    result={'kind':'tokenizer_only_reference_length_audit','tokenizer_sha256':expected,'tokenizers_version':version('tokenizers'),
        'tokenizer_eos_id':151645,'budget':64,'model_inference_executed':False,'data_file_sha256s':{},'splits':{}}
    for split in SPLITS:
        path=ROOT/'data/reading_zh_hans_v2'/(split+'.jsonl');rows=read_jsonl(path)
        groups=[[r['messages'][-1]['content']] if split.startswith('sft_') else r['answers'] for r in rows]
        result['data_file_sha256s'][split]=file_sha256(path);result['splits'][split]=measure(groups,tokenizer)
    write_json(ROOT/'results'/EXPERIMENT/'reference-token-lengths.json',result);return result


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--archive',required=True,type=Path);a=ap.parse_args()
    print(json.dumps(audit(a.archive),ensure_ascii=False,indent=2))
