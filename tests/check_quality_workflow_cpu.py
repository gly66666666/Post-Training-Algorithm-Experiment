"""Run the production quality orchestration on tiny CPU fixtures, including cached rerun.

Only source identity mapping and CPU/dtype fixture configuration are substituted.
Actual token probes, SFT entries, gradient checkpointing, exports, gates and backups run.
The 80-token synthetic answer deliberately cannot pass the 64-token EM gate.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
import uuid
import zipfile

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from data_contracts import read_jsonl,require,write_jsonl
from quality_session import backups,report
from run_cloud_pipeline import LoggedRunner
from run_quality_session import execute
from training_runtime import write_json


def fixtures(work):
    import torch
    from peft import get_peft_model
    from tokenizers import Tokenizer,decoders,models,pre_tokenizers
    from transformers import PreTrainedTokenizerFast,Qwen2Config,Qwen2ForCausalLM
    from chat_contract import configure_tokenizer
    from common import build_lora_config
    torch.manual_seed(42);torch.set_num_threads(1)
    vocab={'<unk>':0,'<|im_start|>':1,'<|im_end|>':2,'<|endoftext|>':3}
    vocab.update({v:i+4 for i,v in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))})
    backend=Tokenizer(models.BPE(vocab,merges=[],unk_token='<unk>'));backend.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder=decoders.ByteLevel()
    tok=PreTrainedTokenizerFast(tokenizer_object=backend,unk_token='<unk>',eos_token='<|im_end|>',pad_token='<|endoftext|>',
        additional_special_tokens=['<|im_start|>','<|im_end|>','<|endoftext|>'])
    cfg=Qwen2Config(vocab_size=len(tok),hidden_size=16,intermediate_size=32,num_hidden_layers=1,num_attention_heads=2,
        num_key_value_heads=1,max_position_embeddings=512,tie_word_embeddings=True,eos_token_id=2,pad_token_id=3)
    base=Qwen2ForCausalLM(cfg)
    with torch.no_grad():base.model.embed_tokens.weight[1].copy_(base.model.embed_tokens.weight[2])
    configure_tokenizer(tok,base);base_path=work/'fixture-base';base.save_pretrained(base_path);tok.save_pretrained(base_path)
    model=get_peft_model(base,build_lora_config({'r':2,'lora_alpha':4,'lora_dropout':0.,'target_modules':['q_proj','v_proj']}))
    adapter=work/'fixture-sft/adapter';model.save_pretrained(adapter);tok.save_pretrained(adapter)
    merged=work/'fixture-sft/merged';model.merge_and_unload().save_pretrained(merged);tok.save_pretrained(merged)
    rows=[{'id':'tiny-'+str(i),'group_id':'g'+str(i),'prompt_hash':'p'+str(i),'source_name':source,
        'messages':[{'role':'user','content':'a'+str(i)}],'answers':['b'*80]} for i,source in enumerate(('cmrc2018','drcd'))]
    samples=work/'samples'
    write_jsonl(rows,samples/'probe_validation.jsonl');write_jsonl(rows,samples/'micro_eval.jsonl')
    write_jsonl([{**r,'messages':r['messages']+[{'role':'assistant','content':r['answers'][0]}]} for r in rows],samples/'micro_train.jsonl')
    plan=json.loads((ROOT/'configs/quality_session.json').read_text(encoding='utf8'))
    plan.update(base_model=str(base_path),base_revision=None,sample_count=2,micro_steps=4,repair_steps=4,dpo_steps=4,
        data_dir=str(work/'fixture-unused-data'))
    for key in ('micro_gate','validation_gate'):plan[key].update(eos_token_id=2,special_token_floor=260)
    return plan,{'sft':str(merged),'dpo':str(merged),'sft_adapter':str(adapter)}


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    work=ROOT/'outputs'/('quality-workflow-cpu-'+uuid.uuid4().hex[:8]);work.mkdir(parents=True)
    plan,source=fixtures(work);state={'status':'running','gates':{},'final_test_used':False,'automatic_shutdown':False}
    import quality_session
    original_config=quality_session.training_config
    def cpu_config(*args,**kwargs):
        # Keep production configuration generation, then select bounded CPU settings.
        from quality_session import immutable
        with patch('quality_session.immutable'):
            cfg=original_config(*args,**kwargs)
        cfg['dtype']='float32';cfg['train'].update(use_cpu=True,bf16=False,fp16=False,disable_tqdm=True)
        cfg['peft'].update(r=2,lora_alpha=4,target_modules=['q_proj','v_proj'])
        immutable(args[0]/'configs'/(args[1]+'.yaml'),cfg);return cfg

    class FixtureRunner(LoggedRunner):
        def __init__(self,*args,**kwargs):super().__init__(*args,**kwargs);self.actual_calls=[]
        def step(self,name,command,capture=False):
            if name=='verify-restore-source-models':
                write_json(work/'source-models.json',source);return
            command=list(command)
            if command[1:3]==['scripts/diagnose_reading.py','probe']:command+=['--allow-cpu']
            self.actual_calls.append(name)
            return super().step(name,command,capture)
    env=dict(os.environ,PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')
    runner=FixtureRunner(ROOT,work/'runs/cpu',env,180)
    args=SimpleNamespace(archive=None,model_root=work/'fixture',min_free_gb=0,task='full')
    with patch('run_quality_session.training_config',side_effect=cpu_config):
        status=execute(plan,args,runner,sys.executable,work,state)
        require(status=='micro_quality_failed','Expected deliberate bounded-answer failure')
        state['status']=status;report(work,state)
        calls_before=len(runner.actual_calls)
        status2=execute(plan,args,runner,sys.executable,work,state)
    training=[n for n in runner.actual_calls if n.endswith('-train') and not n.startswith('probe-')]
    require(training==['micro-control-train','micro-eos-train'],'Rerun added training or failure leaked into formal SFT/DPO')
    require(not any('six-model' in n or 'dpo-eos' in n or n.startswith('sft-eos-') for n in runner.actual_calls),'Gate did not stop expensive dependent stages')
    rerun_calls=runner.actual_calls[calls_before:]
    require(not any(n.startswith('probe-') for n in rerun_calls),'Completed probes reran inference')
    require(status2==status,'Cached rerun changed branch')
    for name in ('micro-control','micro-eos'):
        actual=json.loads((work/'training'/name/'actual_batch_report.json').read_text(encoding='utf8'))
        require(actual['checked_rows']==2,'Production collator was not audited')
    receipt=backups(work,'results','cpu-workflow-'+uuid.uuid4().hex[:8])
    with zipfile.ZipFile(receipt['results']) as z:require(z.testzip() is None,'Failure results backup CRC failed')
    evidence={'scope':'Tiny RANDOM CPU fixtures; NOT real 1.5B repair or Chinese QA quality',
        'source_identity_substituted_for_fixture':True,'actual_production_orchestration':True,
        'original_model_probe_jobs':4,'micro_gate_probe_jobs':2,'probe_token_limits':{'baseline':[32,64,128],'micro':[64]},
        'samples_per_probe':2,'deliberate_failure_reason':'80-token synthetic reference exceeds 64-token EM gate',
        'actual_micro_training_stages':2,'optimizer_steps_per_stage':4,'gradient_checkpointing':True,
        'eos_parameter_id_from_plan':2,'micro_failure_skipped_formal_sft_dpo_evaluation':True,
        'cached_rerun_added_probe_inference':False,'cached_rerun_added_training_updates':False,
        'failure_result_backup_crc_passed':True,'real_model_weights_loaded':False,'gpu_used':False,
        'work':str(work),'gates':state['gates']}
    write_json(a.output,evidence);print(json.dumps(evidence,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
