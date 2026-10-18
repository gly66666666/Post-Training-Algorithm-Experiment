#!/usr/bin/env python3
"""Read-only EOS-row audit and bounded model probes; never load pickle checkpoints."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import struct
import time
import zipfile

from archive_evidence import readonly_without_writer,signature,verify_archive
from data_contracts import ROOT,file_sha256,read_jsonl,require
from quality_contracts import evaluation_module,repetition
from training_runtime import write_json,model_files_fingerprint


def bf16_values(raw):
    return [struct.unpack('<f',struct.pack('<I',v<<16))[0] for v in struct.unpack('<'+'H'*(len(raw)//2),raw)]


def collision_report(rows,eos_id):
    eos=rows[eos_id];duplicates=sorted(k for k,v in rows.items() if v==eos)
    values=bf16_values(eos)
    return {'eos_token_id':eos_id,'exact_equal_token_ids':duplicates,'exact_equal_rows':len(duplicates),
        'eos_row_sha256':hashlib.sha256(eos).hexdigest(),'eos_row_l2':math.sqrt(sum(x*x for x in values)),
        'eos_row_is_zero':not any(values),'max_softmax_probability_from_exact_ties':1/len(duplicates),
        'minimum_eos_nll_from_exact_ties':math.log(len(duplicates)),
        'meaning':'Bound applies to identical unbiased output rows; does not measure actual EOS probability or prove a unique cause of every bad generation'}


def stored_tensor(z,handle,name,key):
    """Random reads from a ZIP_STORED member after full archive verification."""
    info=z.getinfo(name);require(info.compress_type==zipfile.ZIP_STORED,'Use a stored model ZIP for bounded random reads')
    handle.seek(info.header_offset);header=handle.read(30)
    values=struct.unpack('<IHHHHHIIIHH',header);require(values[0]==0x04034b50,'Invalid ZIP local header')
    start=info.header_offset+30+values[-2]+values[-1]
    handle.seek(start);length=struct.unpack('<Q',handle.read(8))[0]
    require(1<=length<=16*2**20,'Unsafe safetensors header')
    tensors=json.loads(handle.read(length));tensor=tensors[key]
    require(tensor['dtype']=='BF16' and len(tensor['shape'])==2,'Expected BF16 embedding matrix')
    rows,dim=tensor['shape'];a,b=tensor['data_offsets']
    require(b-a==rows*dim*2 and start+8+length+b<=start+info.file_size,'Embedding extent differs')
    return start+8+length+a,rows,dim,tensors


def audit_archive(archive,output):
    archive=Path(archive);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    cached=ROOT/'outputs/reading-hans-model-verification.json'
    receipt=json.loads(cached.read_text(encoding='utf8')) if cached.exists() else None
    if not receipt or receipt.get('signature')!=signature(archive):receipt=verify_archive(archive,'models')
    require(receipt['kind']=='models' and receipt['full_crc_and_member_sha256'],'Model archive verification failed')
    contract=json.loads((ROOT/'results/2026-10-17-reading-hans-run/model-identity-contract.json').read_text(encoding='utf8'))
    inventory={r['path']:r for r in receipt['inventory']}
    for name,sha in contract['merged_weight_sha256'].items():
        require(inventory['outputs/reading-hans-session/training/'+name+'/merged/model.safetensors']['sha256']==sha,'Wrong experiment model identity')
    results={};before=signature(archive)
    with readonly_without_writer(archive) as handle,zipfile.ZipFile(handle) as z:
        for stage in ['sft','dpo','dpo-lr1e5','dpo-steps768']:
            root='outputs/reading-hans-session/training/'+stage+'/'
            config=json.loads(z.read(root+'merged/config.json'));adapter=json.loads(z.read(root+'adapter/adapter_config.json'))
            offset,n,dim,tensors=stored_tensor(z,handle,root+'merged/model.safetensors','model.embed_tokens.weight')
            require(config['tie_word_embeddings'] and 'lm_head.weight' not in tensors and 'lm_head.bias' not in tensors,
                'This audit requires a tied, unbiased Qwen output head')
            selected={}
            for token in range(151643,n):
                handle.seek(offset+token*dim*2);selected[token]=handle.read(dim*2)
            result=collision_report(selected,151645)
            first=bf16_values(selected[151644]);eos=bf16_values(selected[151645])
            result.update(special_pool_rows=len(selected),unique_special_rows=len(set(selected.values())),
                eos_vs_im_start_l2=math.sqrt(sum((a-b)**2 for a,b in zip(first,eos))),
                token_rows_trainable_in_saved_adapter=adapter.get('trainable_token_indices'),
                full_embedding_modules_trainable=adapter.get('modules_to_save'),
                tie_word_embeddings=True,hidden_size=dim)
            results[stage]=result
        require(signature(archive)==before,'Archive changed during row audit')
    same=len({r['eos_row_sha256'] for r in results.values()})==1
    finding={'status':'structural_constraint_confirmed','run_id':'20261017-102118-cf7c00',
        'archive_sha256':receipt['archive_sha256'],'models':results,'same_eos_row_across_all_four_models':same,
        'finding':'Frozen tied EOS output row is identical to other reserved-token rows; linear-layer LoRA cannot separate exactly identical output classes',
        'unmeasured':['Actual full-model EOS probabilities/ranks','GPU adapter/merged generation parity','Real-model repair effectiveness'],
        'no_model_inference':True,'no_weights_extracted':True}
    write_json(output/'eos-row-audit.json',finding)
    return finding


def probe(args):
    import torch
    from transformers import AutoConfig,AutoModelForCausalLM,AutoTokenizer
    from chat_contract import configure_tokenizer
    device='cuda' if torch.cuda.is_available() else 'cpu'
    require(device=='cuda' or args.allow_cpu,'Real-model probes require CUDA; CPU must be explicitly enabled for tiny integration tests')
    if device=='cpu':torch.set_num_threads(1)
    config=AutoConfig.from_pretrained(args.model,revision=args.revision,trust_remote_code=False)
    if device=='cpu':require(config.hidden_size<=64 and config.num_hidden_layers<=2 and config.vocab_size<=1024,'CPU probe only accepts tiny synthetic test models')
    dtype=torch.bfloat16 if device=='cuda' else torch.float32
    data=read_jsonl(args.data,'eval');require(0<len(data)<=32,'Probe is bounded to at most 32 rows')
    limits=[int(x) for x in args.token_limits.split(',')];require(all(0<x<=128 for x in limits),'Token limits must be 1..128')
    output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    require(not any(output.glob('predictions-*.jsonl')),'Probe output already exists; reuse the completed receipt or choose a new directory')
    tokenizer=AutoTokenizer.from_pretrained(args.adapter or args.model,revision=None if args.adapter else args.revision,trust_remote_code=False)
    model=AutoModelForCausalLM.from_pretrained(args.model,revision=args.revision,dtype=dtype,attn_implementation='sdpa',trust_remote_code=False)
    if args.adapter:
        from peft import PeftModel
        model=PeftModel.from_pretrained(model,args.adapter)
    configure_tokenizer(tokenizer,model);model=model.to(device).eval();eos=tokenizer.eos_token_id
    evaluator=evaluation_module();started=time.monotonic();records=[];teacher=[]
    torch.manual_seed(42)
    with torch.inference_mode():
        for row in data:
            inputs=tokenizer.apply_chat_template(row['messages'],tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors='pt')
            inputs={k:v.to(device) for k,v in inputs.items() if k in ('input_ids','attention_mask')}
            require(inputs['input_ids'].shape[1]<=1536,'Diagnostic input exceeds cap')
            full=tokenizer.apply_chat_template(row['messages']+[{'role':'assistant','content':row['answers'][0]}],tokenize=True)
            end=max(i for i,t in enumerate(full) if t==eos)
            ids=torch.tensor([full[:end]],device=device)
            logits=model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False).logits[0,-1].float()
            eos_logit=logits[eos];ties=(logits==eos_logit).nonzero().flatten().tolist()
            teacher.append({'id':row['id'],'eos_probability':logits.softmax(-1)[eos].item(),
                'eos_rank_competition':int((logits>eos_logit).sum())+1,'eos_logit':eos_logit.item(),
                'equal_logit_count':len(ties),'first_equal_logit_id':min(ties),'top5_token_ids':logits.topk(5).indices.tolist(),
                'scope':'Teacher forced after first gold alias, not free-generation probability'})
            for cap in limits:
                result=model.generate(**inputs,do_sample=False,max_new_tokens=cap,min_new_tokens=0,
                    eos_token_id=eos,pad_token_id=tokenizer.pad_token_id,forced_eos_token_id=None,
                    return_dict_in_generate=True,output_scores=True,use_cache=True)
                tokens=result.sequences[0,inputs['input_ids'].shape[1]:].tolist()
                text=tokenizer.decode(tokens,skip_special_tokens=True)
                item={'id':row['id'],'prompt_hash':row['prompt_hash'],'source_name':row['source_name'],
                    'output':text,'output_tokens':len(tokens),'generated_token_ids':tokens,'input_tokens':inputs['input_ids'].shape[1],
                    'finish_reason':'stop' if tokens and tokens[-1]==eos else 'length','token_limit':cap,
                    'eos_probabilities':[score[0].float().softmax(-1)[eos].item() for score in result.scores],
                    'em':evaluator.answer_scores(text,row['answers'])['em'],'repetition':repetition(evaluator.normalize_answer(text))}
                with (output/f'predictions-{cap}.jsonl').open('a',encoding='utf8',newline='\n') as f:f.write(json.dumps(item,ensure_ascii=False)+'\n')
                records.append(item)
            print('[probed] '+row['id'],flush=True)
    write_json(output/'teacher-eos.json',teacher)
    write_json(output/'summary.json',{'status':'complete','n':len(data),'device':device,'torch':torch.__version__,
        'model':args.model,'revision':args.revision,'adapter':args.adapter,'data_sha256':file_sha256(args.data),
        'template_file_sha256':file_sha256(ROOT/'templates/qwen_chat.jinja'),'limits':limits,
        'weights':model_files_fingerprint(args.model),'adapter_weights':model_files_fingerprint(args.adapter) if args.adapter else None,
        'dtype':str(dtype),'eos_token_id':eos,'pad_token_id':tokenizer.pad_token_id,
        'decoding':{'do_sample':False,'min_new_tokens':0,'forced_eos_token_id':None,'seed':42},
        'prediction_file_sha256':{str(cap):file_sha256(output/f'predictions-{cap}.jsonl') for cap in limits},
        'teacher_eos_file_sha256':file_sha256(output/'teacher-eos.json'),
        'wall_seconds':time.monotonic()-started,'scope':'Bounded real inference' if not args.allow_cpu else 'CPU test explicitly enabled',
        'mean_teacher_eos_probability':sum(r['eos_probability'] for r in teacher)/len(teacher)})


def main():
    ap=argparse.ArgumentParser(description=__doc__);sub=ap.add_subparsers(dest='task',required=True)
    a=sub.add_parser('weights');a.add_argument('--archive',type=Path,required=True);a.add_argument('--output',type=Path,required=True)
    a=sub.add_parser('probe');a.add_argument('--model',required=True);a.add_argument('--revision');a.add_argument('--adapter')
    a.add_argument('--data',required=True);a.add_argument('--output',required=True);a.add_argument('--token-limits',default='32,64,128')
    a.add_argument('--allow-cpu',action='store_true',help='Tiny integration tests only; not for a real 1.5B CPU model')
    args=ap.parse_args()
    if args.task=='weights':print(json.dumps(audit_archive(args.archive,args.output),ensure_ascii=False,indent=2))
    else:probe(args)


if __name__=='__main__':main()
