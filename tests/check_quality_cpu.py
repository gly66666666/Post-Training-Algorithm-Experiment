"""Real PEFT/SFT collator integration with TINY CPU models; no 1.5B inference."""
import argparse
import copy
import json
from pathlib import Path
import sys
import tempfile
import zipfile

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from chat_contract import check_actual_sft_batch,configure_tokenizer
from common import build_lora_config
from data_contracts import read_jsonl,require
from training_runtime import write_json


def targeted_tokens(work):
    import torch
    from peft import get_peft_model,PeftModel
    from transformers import Qwen2Config,Qwen2ForCausalLM
    torch.manual_seed(42);torch.set_num_threads(1)
    cfg=Qwen2Config(vocab_size=40,hidden_size=16,intermediate_size=32,num_hidden_layers=1,
        num_attention_heads=2,num_key_value_heads=1,tie_word_embeddings=True,eos_token_id=2,pad_token_id=3)
    base=Qwen2ForCausalLM(cfg)
    with torch.no_grad():base.model.embed_tokens.weight[4:13].copy_(base.model.embed_tokens.weight[2].expand(9,-1))
    original=copy.deepcopy(base.state_dict());observations={}
    for fixed in (False,True):
        torch.manual_seed(42);model=Qwen2ForCausalLM(cfg);model.load_state_dict(original)
        peft={'r':2,'lora_alpha':4,'lora_dropout':0.,'target_modules':['q_proj','v_proj']}
        if fixed:peft['trainable_token_indices']=[2]
        model=get_peft_model(model,build_lora_config(peft));model.train()
        optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.02,weight_decay=0.)
        ids=torch.tensor([[14,15,16,2],[14,17,16,2]]);labels=torch.full_like(ids,-100);labels[:,-1]=2
        for _ in range(120):
            optimizer.zero_grad();loss=model(input_ids=ids,labels=labels).loss;loss.backward();optimizer.step()
        model.eval()
        with torch.no_grad():expected=model(input_ids=ids).logits;prob=expected[:,2].softmax(-1)[:,2].mean().item()
        target='eos_row_trainable' if fixed else 'linear_lora_only'
        observations[target]={'optimizer_steps':120,'teacher_eos_probability':prob,'final_loss':loss.item(),
            'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad)}
        if not fixed:require(prob<=.100001,'Frozen duplicated output classes unexpectedly separated');continue
        require(prob>.9,'Targeted EOS repair did not learn the synthetic stop task')
        adapter=work/'adapter';model.save_pretrained(adapter)
        reloaded_base=Qwen2ForCausalLM(cfg);reloaded_base.load_state_dict(original)
        reloaded=PeftModel.from_pretrained(reloaded_base,adapter).eval()
        with torch.no_grad():reload_logits=reloaded(input_ids=ids).logits
        require(torch.allclose(expected,reload_logits,atol=1e-5,rtol=1e-5),'Adapter reload changed logits')
        merged=reloaded.merge_and_unload().eval()
        require(merged.lm_head.weight.data_ptr()==merged.model.embed_tokens.weight.data_ptr(),'Merge lost tied weights')
        differences=merged.model.embed_tokens.weight.detach()-original['model.embed_tokens.weight']
        changed=(differences.abs().sum(-1)>0).nonzero().flatten().tolist()
        require(changed==[2],f'Unexpected embedding rows changed: {changed}')
        merged.save_pretrained(work/'merged')
        reread=Qwen2ForCausalLM.from_pretrained(work/'merged').eval()
        with torch.no_grad():merged_logits=reread(input_ids=ids).logits
        require(torch.allclose(expected,merged_logits,atol=2e-5,rtol=2e-5),'Merged reload changed logits')
        observations[target].update(changed_embedding_rows=changed,adapter_reload_max_abs=(expected-reload_logits).abs().max().item(),
            merged_reload_max_abs=(expected-merged_logits).abs().max().item(),tied_output_head_verified=True)
    return observations


def actual_collator(archive,work):
    import torch
    from datasets import Dataset
    from transformers import AutoTokenizer,Qwen2Config,Qwen2ForCausalLM
    from trl import SFTConfig,SFTTrainer
    from archive_evidence import readonly_without_writer,signature
    receipt=json.loads((ROOT/'outputs/reading-hans-model-verification.json').read_text(encoding='utf8'))
    require(signature(archive)==receipt['signature'] and receipt['full_crc_and_member_sha256'],'Use the verified archive')
    tokenizer_dir=work/'actual-tokenizer';tokenizer_dir.mkdir()
    prefix='outputs/reading-hans-session/training/sft/merged/'
    with readonly_without_writer(archive) as h,zipfile.ZipFile(h) as z:
        for name in ['tokenizer.json','tokenizer_config.json','special_tokens_map.json','vocab.json','merges.txt','added_tokens.json']:
            if prefix+name in z.namelist():(tokenizer_dir/name).write_bytes(z.read(prefix+name))
    tok=AutoTokenizer.from_pretrained(tokenizer_dir);configure_tokenizer(tok)
    model=Qwen2ForCausalLM(Qwen2Config(vocab_size=151936,hidden_size=8,intermediate_size=16,
        num_hidden_layers=1,num_attention_heads=1,num_key_value_heads=1,tie_word_embeddings=True))
    configure_tokenizer(tok,model)
    rows=read_jsonl(ROOT/'data/reading_zh_hans_v2/sft_train.jsonl','sft')
    validation=read_jsonl(ROOT/'data/reading_zh_hans_v2/sft_validation.jsonl','sft')
    to_ds=lambda data:Dataset.from_list([{'messages':r['messages']} for r in data])
    trainer=SFTTrainer(model=model,processing_class=tok,train_dataset=to_ds(rows),eval_dataset=to_ds(validation),
        args=SFTConfig(output_dir=str(work/'collator'),use_cpu=True,bf16=False,fp16=False,max_length=1536,
            packing=False,assistant_only_loss=True,dataset_num_proc=None,report_to=[],eos_token='<|im_end|>'))
    report=check_actual_sft_batch(trainer,True,rows,validation)
    report.update(scope='Actual 3072/128 frozen rows and actual tokenizer/TRL collator; tiny model allocated, NO model forward')
    return report


def production_entry(work):
    """Exercise actual selected-row PEFT through stop/resume/final export checks."""
    import os
    import torch
    from tokenizers import Tokenizer,decoders,models,pre_tokenizers
    from transformers import PreTrainedTokenizerFast,Qwen2Config,Qwen2ForCausalLM
    from data_contracts import write_jsonl
    from run_cloud_pipeline import LoggedRunner
    from run_reading_session import train_job
    vocab={'<unk>':0,'<|im_start|>':1,'<|im_end|>':2,'<|endoftext|>':3}
    vocab.update({v:i+4 for i,v in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))})
    backend=Tokenizer(models.BPE(vocab,merges=[],unk_token='<unk>'))
    backend.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False);backend.decoder=decoders.ByteLevel()
    tokenizer=PreTrainedTokenizerFast(tokenizer_object=backend,unk_token='<unk>',eos_token='<|im_end|>',pad_token='<|endoftext|>',
        additional_special_tokens=['<|im_start|>','<|im_end|>','<|endoftext|>'])
    base=work/'entry-base';tokenizer.save_pretrained(base);torch.manual_seed(42)
    Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tokenizer),hidden_size=16,intermediate_size=32,num_hidden_layers=1,
        num_attention_heads=2,num_key_value_heads=1,max_position_embeddings=512,eos_token_id=2,pad_token_id=3,tie_word_embeddings=True)).save_pretrained(base)
    write_jsonl([{'id':str(i),'messages':[{'role':'user','content':'a'+str(i)},{'role':'assistant','content':'b'}]} for i in range(4)],work/'entry-sft.jsonl')
    output=work/'production';output.mkdir()
    cfg={'model':str(base),'data':str(work/'entry-sft.jsonl'),'out_dir':str(output/'training/sft'),'seed':42,'dtype':'float32',
        'peft':{'r':2,'lora_alpha':4,'lora_dropout':0.,'target_modules':['q_proj','v_proj'],'trainable_token_indices':[2]},
        'sft':{'max_length':256,'packing':False,'assistant_only_loss':True,'dataset_num_proc':None},
        'train':{'use_cpu':True,'bf16':False,'fp16':False,'per_device_train_batch_size':1,'gradient_accumulation_steps':2,
            'learning_rate':1e-3,'logging_steps':1,'save_strategy':'steps','save_steps':2,'save_total_limit':2,
            'gradient_checkpointing':False,'report_to':[],'disable_tqdm':True}}
    write_json(output/'configs/sft.yaml',cfg)
    env=dict(os.environ,PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')
    runner=LoggedRunner(ROOT,output/'runs/tiny',env,180)
    job={'name':'sft','stage':'sft','steps':4,'resume_smoke':True}
    train_job(job,output,sys.executable,runner,0);train_job(job,output,sys.executable,runner,0)
    calls=[json.loads(p.read_text(encoding='utf8')) for p in (output/'training/sft/telemetry').glob('*.json')]
    require(sorted(c['executed_optimizer_steps'] for c in calls)==[2,2],'Production selected-row resume steps differ')
    from types import SimpleNamespace
    from diagnose_reading import probe
    from quality_contracts import parity_report,quality_gate
    probe_data=work/'tiny-probe.jsonl'
    records=[{'id':str(i),'group_id':str(i),'prompt_hash':'p'+str(i),'source_name':source,
        'messages':[{'role':'user','content':'a'+str(i)}],'answers':['b']} for i,source in enumerate(('cmrc2018','drcd'))]
    write_jsonl(records,probe_data)
    for label,model,adapter in [('adapter',base,output/'training/sft/adapter'),('merged',output/'training/sft/merged',None)]:
        probe(SimpleNamespace(model=str(model),revision=None,adapter=str(adapter) if adapter else None,data=probe_data,
            output=work/('tiny-probe-'+label),token_limits='2,4',allow_cpu=True))
    a=read_jsonl(work/'tiny-probe-adapter/predictions-4.jsonl');b=read_jsonl(work/'tiny-probe-merged/predictions-4.jsonl')
    parity=parity_report(a,b,probability_tolerance=1e-5,min_matching_rate=1.)
    require(parity['passed'],'Tiny probe adapter/merged tokens differ')
    quality_gate(records,b,{'min_nonempty_rate':0.,'min_natural_stop_rate':0.,'min_em_percent':0.,'max_mean_repetition':1.,'eos_token_id':2})
    return {'selected_row_peft_in_production_entry':True,'stop_resume_executed_steps':[2,2],
        'final_adapter_and_merged_export_verification':True,'completed_rerun_added_optimizer_steps':False,
        'tiny_cpu_raw_token_eos_probe_and_parity':parity}


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--archive',type=Path)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='quality-cpu-',dir=ROOT/'outputs') as temp:
        work=Path(temp);report={'scope':'Synthetic tiny CPU learning/serialization plus optional real-data collator audit',
            'targeted_tokens':targeted_tokens(work),'production_entry':production_entry(work),'real_gpu_generation_performed':False}
        if a.archive:report['actual_collator']=actual_collator(a.archive,work)
        write_json(a.output,report)
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
