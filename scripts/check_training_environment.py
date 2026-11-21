#!/usr/bin/env python3
"""Probe actual CUDA and training/resume capabilities without installing or downloading."""
import argparse
from importlib.metadata import PackageNotFoundError,distributions,version
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import sysconfig
import tempfile

from data_contracts import ROOT,require
from training_runtime import write_json


PACKAGES={'torch':'torch','transformers':'transformers','trl':'trl','peft':'peft','datasets':'datasets',
    'accelerate':'accelerate','numpy':'numpy','pyyaml':'yaml','huggingface-hub':'huggingface_hub',
    'tokenizers':'tokenizers','safetensors':'safetensors','matplotlib':'matplotlib','Markdown':'markdown',
    'opencc-python-reimplemented':'opencc'}


def checkpoint_floor(torch_version):
    """The frozen workflow uses Transformers' guarded optimizer/RNG checkpoint reader."""
    match=re.match(r'^(\d+)\.(\d+)',torch_version or '')
    return bool(match and tuple(map(int,match.groups()))>=(2,6))


def driver_probe():
    try:
        p=subprocess.run(['nvidia-smi','--query-gpu=name,driver_version','--format=csv,noheader'],
            capture_output=True,text=True,timeout=10)
        return {'available':p.returncode==0 and bool(p.stdout.strip()),'devices':p.stdout.strip()[:1500]}
    except (OSError,subprocess.TimeoutExpired):return {'available':False,'devices':''}


def tiny_training_resume(work):
    import torch
    from datasets import Dataset
    from tokenizers import Tokenizer,decoders,models,pre_tokenizers
    from transformers import PreTrainedTokenizerFast,Qwen2Config,Qwen2ForCausalLM
    from trl import SFTConfig,SFTTrainer
    from chat_contract import check_actual_sft_batch,configure_tokenizer
    from common import build_lora_config
    torch.set_num_threads(1);torch.manual_seed(42)
    vocab={'<unk>':0,'<|im_start|>':1,'<|im_end|>':2,'<|endoftext|>':3}
    vocab.update({v:i+4 for i,v in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))})
    backend=Tokenizer(models.BPE(vocab,merges=[],unk_token='<unk>'));backend.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder=decoders.ByteLevel()
    tok=PreTrainedTokenizerFast(tokenizer_object=backend,unk_token='<unk>',eos_token='<|im_end|>',pad_token='<|endoftext|>',
        additional_special_tokens=['<|im_start|>','<|im_end|>','<|endoftext|>'])
    model=Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tok),hidden_size=16,intermediate_size=32,num_hidden_layers=1,
        num_attention_heads=2,num_key_value_heads=1,max_position_embeddings=256,tie_word_embeddings=True))
    configure_tokenizer(tok,model);model.config.use_cache=False
    rows=[{'messages':[{'role':'user','content':'a'+str(i)},{'role':'assistant','content':'b'}]} for i in range(2)]
    common={'use_cpu':True,'bf16':False,'fp16':False,'per_device_train_batch_size':1,'report_to':[],
        'disable_tqdm':True,'learning_rate':.001,'gradient_checkpointing':True,'logging_steps':1}
    trainer=SFTTrainer(model=model,processing_class=tok,train_dataset=Dataset.from_list(rows),
        peft_config=build_lora_config({'r':2,'lora_alpha':4,'lora_dropout':0.,'target_modules':['q_proj','v_proj'],'trainable_token_indices':[2]}),
        args=SFTConfig(output_dir=str(work/'sft'),max_steps=2,max_length=256,packing=False,assistant_only_loss=True,
            dataset_num_proc=None,eos_token='<|im_end|>',save_strategy='steps',save_steps=1,save_total_limit=2,**common))
    batch=check_actual_sft_batch(trainer,True,rows)
    trainer.train();trainer.train(resume_from_checkpoint=str(work/'sft/checkpoint-1'))
    require(trainer.state.global_step==2,'Tiny checkpoint resume did not reach expected optimizer step')
    trainer.save_model(work/'adapter');merged=trainer.model.merge_and_unload();merged.config.use_cache=False
    require(merged.lm_head.weight.data_ptr()==merged.model.embed_tokens.weight.data_ptr(),'EOS row merge lost tied head')
    if os.environ.get('POSTTRAIN_ENV_SFT_ONLY') == '1':
        return {'passed':True,'sft_optimizer_step':2,'resumed_from_step':1,'assistant_mask':batch['ok'],
                'eos_row_peft_and_merge':True,'scope':'Tiny CPU SFT, checkpoint resume and EOS merge'}
    from trl import DPOConfig
    from dpo_compat import ContractDPOTrainer,check_prepared_dpo
    preference=[{'prompt':[{'role':'user','content':'a'+str(i)}],
        'chosen':[{'role':'assistant','content':'b'}],'rejected':[{'role':'assistant','content':'c'}]} for i in range(2)]
    dpo=ContractDPOTrainer(model=merged,ref_model=None,processing_class=tok,train_dataset=Dataset.from_list(preference),
        peft_config=build_lora_config({'r':2,'lora_alpha':4,'lora_dropout':0.,'target_modules':['q_proj','v_proj']}),
        args=DPOConfig(output_dir=str(work/'dpo'),max_steps=1,max_length=256,beta=.1,loss_type=['sigmoid'],
            loss_weights=[1.],precompute_ref_log_probs=True,save_strategy='no',**common))
    dpo_tokens=check_prepared_dpo(dpo,tok,preference,None,256);dpo.train()
    return {'passed':True,'sft_optimizer_step':2,'resumed_from_step':1,'dpo_optimizer_step':1,
        'assistant_mask':batch['ok'],'dpo_tokens':dpo_tokens,'eos_row_peft_and_merge':True,
        'scope':'Tiny random CPU SFT/resume/DPO with actual interfaces; separate tiny BF16 CUDA check, no real model inference'}


def probe(level='inventory',allow_cpu=False,workspace=None):
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_DATASETS_OFFLINE='1')
    report={'python':sys.executable,'python_version':sys.version.split()[0],'versions':{},'missing':[],'errors':[],
        'parent_sites':list(dict.fromkeys(p for p in [*sys.path,*[sysconfig.get_paths()[k] for k in ('purelib','platlib')]]
            if p and Path(p).is_dir() and Path(p).name in ('site-packages','dist-packages'))),
        'driver':driver_probe(),'cuda_required':not allow_cpu,'level':level,'no_installation':True,'no_model_download':True}
    for name in PACKAGES:
        try:report['versions'][name]=version(name)
        except PackageNotFoundError:report['missing'].append(name)
    report['protected_wheels']={}
    for distribution in distributions():
        name=(distribution.metadata.get('Name') or '').lower().replace('_','-')
        if name in ('torch','triton','pytorch-triton') or name.startswith('nvidia-'):
            if re.fullmatch(r'[a-z0-9.-]+',name):report['protected_wheels'][name]=distribution.version
    try:
        import torch
        report.update(torch_import=True,torch_python_version=str(torch.__version__),cuda_runtime=torch.version.cuda,cuda_available=torch.cuda.is_available())
        report['checkpoint_reader_supported']=checkpoint_floor(report['versions'].get('torch'))
        if not report['checkpoint_reader_supported']:
            report['errors'].append({'category':'checkpoint_reader','message':'This workflow restores optimizer/RNG state; its Transformers reader requires PyTorch >=2.6, not an exact 2.6.0/CUDA12.4 match'})
        if torch.cuda.is_available():
            report['gpu']=torch.cuda.get_device_name(0)
            a=torch.randn(32,32,device='cuda',dtype=torch.bfloat16,requires_grad=True)
            (a@a).float().square().mean().backward();torch.cuda.synchronize()
            require(bool(torch.isfinite(a.grad).all()),'Nonfinite CUDA BF16 backward')
            report['bf16_backward']=True
            q=torch.randn(1,2,8,16,device='cuda',dtype=torch.bfloat16,requires_grad=True)
            torch.nn.functional.scaled_dot_product_attention(q,q,q,is_causal=True).float().square().mean().backward()
            torch.cuda.synchronize();require(bool(torch.isfinite(q.grad).all()),'Nonfinite CUDA BF16 SDPA backward')
            report['sdpa_backward']=True
        elif not allow_cpu:
            report['errors'].append({'category':'cuda','message':'CUDA unavailable: check GPU passthrough/driver or whether this interpreter has a CPU-only torch build'})
    except Exception as exc:
        report['errors'].append({'category':'torch','message':f'{type(exc).__name__}: {exc}'[:2000]})
    report['core_reusable']=bool(not report['errors'] and report.get('torch_import') and report.get('checkpoint_reader_supported') and
        (allow_cpu or report.get('sdpa_backward')))
    if report['missing'] or not report['core_reusable']:
        report['status']='needs_attention';return report
    try:
        import importlib
        for name,module in PACKAGES.items():importlib.import_module(module)
        # Frozen text transformation is part of the data contract; this small
        # dependency is intentionally exact, unlike CUDA/PyTorch/report versions.
        require(report['versions']['opencc-python-reimplemented']=='0.1.7','Frozen OpenCC policy requires 0.1.7')
        from peft import LoraConfig
        require('trainable_token_indices' in LoraConfig.__dataclass_fields__,'PEFT lacks targeted EOS-row training')
        guard=getattr(importlib.import_module('transformers.utils.import_utils'),'check_torch_load_is_safe',None)
        if guard:guard()
        import matplotlib
        matplotlib.use('Agg')
        from matplotlib import pyplot as plt
        figure,_=plt.subplots(layout='constrained');plt.close(figure)
        if level=='runtime':
            with tempfile.TemporaryDirectory(prefix='environment-smoke-',dir=workspace) as temp:
                report['runtime_smoke']=tiny_training_resume(Path(temp))
        report['status']='compatible'
    except Exception as exc:
        report['errors'].append({'category':'training_api','message':f'{type(exc).__name__}: {exc}'[:2000]})
        report['status']='needs_attention'
    return report


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--level',choices=['inventory','runtime'],default='inventory');ap.add_argument('--allow-cpu',action='store_true');args=ap.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    value=probe(args.level,args.allow_cpu,args.output.parent);write_json(args.output,value)
    print(json.dumps(value,ensure_ascii=False,indent=2));raise SystemExit(0 if value['status']=='compatible' else 2)
