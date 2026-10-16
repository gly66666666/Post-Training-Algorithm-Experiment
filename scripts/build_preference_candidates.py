#!/usr/bin/env python
"""Sample training-only negative candidates. Never auto-promote them to preference labels."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path

from data_contracts import ROOT,digest,file_sha256,read_jsonl,require
from eval_suite import recover_partial_tail,safe_csv,scorer
from training_runtime import model_files_fingerprint,write_json


def sample_seed(seed,row_id,index):return int(digest([seed,row_id,index])[:8],16)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--model',required=True)
    ap.add_argument('--data',type=Path,default=ROOT/'data/mini_zh/pref_train.jsonl');ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--count',type=int,default=2);ap.add_argument('--limit',type=int,default=64);ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--max-new-tokens',type=int,default=64);ap.add_argument('--device',choices=['cpu','cuda'],default='cuda');args=ap.parse_args()
    require(args.count>0 and args.limit>0 and args.max_new_tokens>0,'Positive sample/token counts required')
    rows=read_jsonl(args.data,'preference')[:args.limit]
    require(all(r.get('source_split')=='train' for r in rows),'Candidate sampling is restricted to training data')
    require(Path(args.model).is_dir() and not (Path(args.model)/'adapter_config.json').exists(),'Use an existing SFT merged directory')
    meta={'schema_version':1,'model':str(Path(args.model).resolve()),'weights':model_files_fingerprint(args.model),
        'data_sha256':file_sha256(args.data),'template_sha256':file_sha256(ROOT/'templates/qwen_chat.jinja'),'count':args.count,'limit':args.limit,
        'seed':args.seed,'seed_rule':'first 8 SHA256 hex digits of canonical [seed, row_id, candidate_index]',
        'device':args.device,'decoding':{'do_sample':True,'temperature':0.7,'top_p':0.9,'max_new_tokens':args.max_new_tokens},
        'versions':{k:version(k) for k in ('torch','transformers','tokenizers')},'script_sha256':file_sha256(__file__)}
    metadata=args.output.with_suffix('.meta.json');args.output.parent.mkdir(parents=True,exist_ok=True)
    if metadata.exists():require(json.loads(metadata.read_text(encoding='utf-8'))==meta,'Candidate run contract changed; use a new output')
    else:
        require(not args.output.exists(),'Candidate output lacks metadata');write_json(metadata,meta)
    recover_partial_tail(args.output)
    expected={r['id']+'/sample-'+str(i):(r,i) for r in rows for i in range(args.count)}
    cached=read_jsonl(args.output) if args.output.exists() and args.output.stat().st_size else []
    seen=set()
    for row in cached:
        require(row['id'] in expected and row['id'] not in seen,'Unknown/duplicate candidate')
        original,index=expected[row['id']]
        require(row['prompt_hash']==original['prompt_hash'] and row['sample_seed']==sample_seed(args.seed,original['id'],index),'Candidate prompt/RNG metadata differs')
        require(isinstance(row.get('output'),str),'Candidate output text missing');seen.add(row['id'])
    if len(seen)<len(expected):
        import torch
        from transformers import AutoModelForCausalLM,AutoTokenizer
        from chat_contract import configure_tokenizer
        from common import from_pretrained_dtype_kwargs
        tokenizer=AutoTokenizer.from_pretrained(args.model,trust_remote_code=False);configure_tokenizer(tokenizer)
        model=AutoModelForCausalLM.from_pretrained(args.model,attn_implementation='sdpa',**from_pretrained_dtype_kwargs(AutoModelForCausalLM,'bfloat16' if args.device=='cuda' else 'float32')).to(args.device).eval()
        configure_tokenizer(tokenizer,model)
        with args.output.open('a',encoding='utf-8',newline='\n') as output,torch.inference_mode():
            for key,(row,index) in expected.items():
                if key in seen:continue
                inputs=tokenizer.apply_chat_template(row['prompt'],add_generation_prompt=True,tokenize=True,return_dict=True,return_tensors='pt')
                require(inputs['input_ids'].shape[1]<=1536,'Candidate prompt too long; no silent truncation')
                inputs={k:v.to(args.device) for k,v in inputs.items() if k in ('input_ids','attention_mask')}
                seed=sample_seed(args.seed,row['id'],index);torch.manual_seed(seed)
                generated=model.generate(**inputs,do_sample=True,temperature=0.7,top_p=0.9,max_new_tokens=args.max_new_tokens,eos_token_id=tokenizer.eos_token_id,pad_token_id=tokenizer.pad_token_id,use_cache=True)[0,inputs['input_ids'].shape[1]:].tolist()
                record={'id':key,'source_id':row['id'],'prompt_hash':row['prompt_hash'],'sample_seed':seed,'candidate_index':index,
                    'output':tokenizer.decode(generated,skip_special_tokens=True),'output_tokens':len(generated),
                    'finish_reason':'stop' if generated and generated[-1]==tokenizer.eos_token_id else 'length'}
                output.write(json.dumps(record,ensure_ascii=False)+'\n');output.flush();print('[candidate] '+key,flush=True)
    records=read_jsonl(args.output);require({r['id'] for r in records}==set(expected),'Missing candidate records')
    review=[];evaluation=scorer()
    for candidate in records:
        row,index=expected[candidate['id']];scores=evaluation.answer_scores(candidate['output'],row['gold_answers'])
        review.append({'id':candidate['id'],'source_id':row['id'],'prompt':row['prompt'][0]['content'],'gold_answers':json.dumps(row['gold_answers'],ensure_ascii=False),
            'candidate':candidate['output'],'em':scores['em'],'char_f1':scores['char_f1'],'finish_reason':candidate['finish_reason'],
            'possible_negative_for_review':bool(candidate['output'].strip()) and scores['em']==0,
            'label_status':'unreviewed_model_candidate','review_decision':'','review_notes':''})
    safe_csv(args.output.parent/'candidate-review.generated.csv',review)
    write_json(args.output.parent/'candidate-summary.json',{'status':'complete','prompts':len(rows),'candidates':len(records),
        'possible_negatives_for_review':sum(r['possible_negative_for_review'] for r in review),
        'scope':'Training-only model samples; automatic lexical scoring is a review aid, not validated preference labels. Existing training files untouched.'})


if __name__=='__main__':main()
