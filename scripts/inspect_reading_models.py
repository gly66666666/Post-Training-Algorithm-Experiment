#!/usr/bin/env python3
"""Inspect verified model ZIP headers without extracting weights or loading pickle."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import struct
import zipfile

from archive_evidence import inspect_entries,readonly_without_writer,require,signature,write_json

ROOT=Path(__file__).resolve().parents[1]
EXPERIMENT='2026-10-17-reading-hans-run'
PREFIX='outputs/reading-hans-session/training/'
STEPS={'sft':384,'dpo':384,'dpo-lr1e5':384,'dpo-steps768':768}


def bind_identity(records,identity):
    """Bind model weights to hashes actually recorded by the completed generation suite."""
    for stage,sha in identity['merged_weight_sha256'].items():
        name=PREFIX+stage+'/merged/model.safetensors'
        require(records.get(name,{}).get('sha256')==sha,'Model belongs to another run: '+stage)
    require(records.get('data/reading_zh_hans_v2/manifest.json',{}).get('sha256')==identity['data_manifest_sha256'],
        'Model backup data differs from evaluated data')


def tensor_header(z,name):
    info=z.getinfo(name)
    with z.open(name) as h:
        prefix=h.read(8);require(len(prefix)==8,'Truncated tensor header')
        length=struct.unpack('<Q',prefix)[0]
        require(1<=length<=16*2**20 and length+8<=info.file_size,'Unsafe tensor header length')
        header=json.loads(h.read(length))
    widths={'F64':8,'F32':4,'F16':2,'BF16':2,'I64':8,'I32':4,'I16':2,'I8':1,'U8':1,'BOOL':1,'F8_E4M3':1,'F8_E5M2':1}
    tensors={k:v for k,v in header.items() if k!='__metadata__'};intervals=[];parameters=0;dtypes=Counter()
    for key,t in tensors.items():
        shape=t['shape'];dtype=t['dtype'];a,b=t['data_offsets']
        require(dtype in widths and all(isinstance(d,int) and d>=0 for d in shape),'Unsupported shape/dtype')
        count=math.prod(shape)
        require(0<=a<=b and b-a==count*widths[dtype],'Tensor extent differs: '+key)
        intervals.append((a,b));parameters+=count;dtypes[dtype]+=count
    cursor=0
    for a,b in sorted(intervals):require(a==cursor,'Tensor gaps/overlap');cursor=b
    require(cursor==info.file_size-8-length,'Tensor data size mismatch')
    return {'file_bytes':info.file_size,'header_bytes':length,'tensor_count':len(tensors),
        'parameter_elements':parameters,'dtype_elements':dict(dtypes),'tensors':tensors}


def inspect(archive,receipt,identity):
    archive=Path(archive);require(receipt['status']=='verified' and receipt['kind']=='models' and
        receipt['full_crc_and_member_sha256'] and receipt['signature']==signature(archive),'Unverified or changed model archive')
    result={'run_id':identity['run_id'],'archive_sha256':receipt['archive_sha256'],
        'full_crc_and_member_sha256':True,'evaluation_model_hashes_match':True,
        'verified_utc':receipt.get('verified_utc'),'archive_bytes':receipt['signature']['bytes'],
        'archive_members':receipt.get('zip_members'),'uncompressed_bytes':receipt.get('uncompressed_bytes'),
        'no_model_inference_executed':True,'no_pickle_deserialized':True,'models':{}}
    with readonly_without_writer(archive) as handle,zipfile.ZipFile(handle) as z:
        _,records,_=inspect_entries(z);bind_identity(records,identity)
        for stage,step in STEPS.items():
            root=PREFIX+stage+'/';merged=tensor_header(z,root+'merged/model.safetensors')
            adapter=tensor_header(z,root+'adapter/adapter_model.safetensors')
            checkpoint=root+f'checkpoint-{step}/'
            require(records[root+'adapter/adapter_model.safetensors']['sha256']==records[checkpoint+'adapter_model.safetensors']['sha256'],
                'Final adapter and checkpoint differ')
            state=json.loads(z.read(checkpoint+'trainer_state.json'))
            require(state['global_step']==step,'Final checkpoint step differs')
            # Existence is audited without deserializing potentially unsafe optimizer/RNG files.
            restore_files=[n[len(checkpoint):] for n in records if n.startswith(checkpoint)]
            config=json.loads(z.read(root+'merged/config.json'));peft=json.loads(z.read(root+'adapter/adapter_config.json'))
            for key,expected in [('eos_token_id',151645),('pad_token_id',151643)]:require(config.get(key)==expected,'EOS/PAD config differs')
            target_counts=Counter(k.split('.')[-3] for k in adapter['tensors'] if '.lora_' in k)
            ranked=[v['shape'][0] if '.lora_A.' in k else v['shape'][1] for k,v in adapter['tensors'].items() if '.lora_A.' in k or '.lora_B.' in k]
            if ranked:require(all(rank==peft['r'] for rank in ranked),'Adapter rank shapes differ')
            tokenizer_checks={}
            if identity.get('tokenizer_sha256'):
                for folder in ['merged/','adapter/',f'checkpoint-{step}/']:
                    record=records.get(root+folder+'tokenizer.json',{})
                    require(record.get('sha256')==identity['tokenizer_sha256'],'Tokenizer copy differs from evaluated tokenizer')
                    tokenizer_checks[folder.rstrip('/')]=record['sha256']
            restore_artifacts={key:{k:records[checkpoint+key][k] for k in ['bytes','sha256']} for key in restore_files if key in ['optimizer.pt','scheduler.pt','rng_state.pth']}
            merged.pop('tensors');adapter.pop('tensors')
            result['models'][stage]={'merged':merged,'adapter':adapter,'final_adapter_equals_checkpoint':True,
                'merged_weight_sha256':records[root+'merged/model.safetensors']['sha256'],
                'adapter_weight_sha256':records[root+'adapter/adapter_model.safetensors']['sha256'],
                'merged_weight_shards':1,'tokenizer_copies_sha256':tokenizer_checks,
                'adapter_rank_shapes_verified':bool(ranked) and len(ranked)==adapter['tensor_count'],
                'adapter_target_tensor_counts':dict(sorted(target_counts.items())),
                'resume_artifacts':restore_artifacts,
                'checkpoint_global_step':step,'optimizer_scheduler_rng_files_present':all(any(n.startswith(stem) for n in restore_files) for stem in ['optimizer.','scheduler.','rng_state']),
                'config':{k:config.get(k) for k in ['model_type','tie_word_embeddings','eos_token_id','pad_token_id','hidden_size','intermediate_size','num_hidden_layers','num_attention_heads','num_key_value_heads','vocab_size']},
                'peft':{k:peft.get(k) for k in ['r','lora_alpha','target_modules','modules_to_save','trainable_token_indices']}}
        require(signature(archive)==receipt['signature'],'Source changed during header inspection')
    return result


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--archive',type=Path,required=True);a=ap.parse_args()
    receipt=json.loads((ROOT/'outputs/reading-hans-model-verification.json').read_text(encoding='utf8'))
    identity=json.loads((ROOT/'results'/EXPERIMENT/'model-identity-contract.json').read_text(encoding='utf8'))
    result=inspect(a.archive,receipt,identity)
    path=ROOT/'results'/EXPERIMENT/'model-verification.json';write_json(path,result);print(path)
