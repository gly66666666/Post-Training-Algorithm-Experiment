"""Actual new runner on tiny random CPU models; no real-model quality conclusions."""
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from data_contracts import write_jsonl
from run_cloud_pipeline import LoggedRunner
from run_reading_session import train_job
from training_runtime import write_json


def main():
    import matplotlib,markdown  # optional integration profile must include analysis dependencies
    import torch,yaml
    from tokenizers import Tokenizer,decoders,models,pre_tokenizers
    from transformers import PreTrainedTokenizerFast,Qwen2Config,Qwen2ForCausalLM
    torch.set_num_threads(1)
    work=ROOT/'outputs'/('reading-cpu-smoke-'+uuid.uuid4().hex[:8]);work.mkdir(parents=True)
    vocab={'<unk>':0,'<|im_start|>':1,'<|im_end|>':2,'<|endoftext|>':3}
    vocab.update({v:i+4 for i,v in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))})
    backend=Tokenizer(models.BPE(vocab,merges=[],unk_token='<unk>'))
    backend.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False);backend.decoder=decoders.ByteLevel()
    tokenizer=PreTrainedTokenizerFast(tokenizer_object=backend,unk_token='<unk>',eos_token='<|im_end|>',pad_token='<|endoftext|>',
        additional_special_tokens=['<|im_start|>','<|im_end|>','<|endoftext|>'])
    base=work/'base';tokenizer.save_pretrained(base);torch.manual_seed(42)
    Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tokenizer),hidden_size=32,intermediate_size=64,num_hidden_layers=1,
        num_attention_heads=2,num_key_value_heads=1,max_position_embeddings=512,eos_token_id=2,pad_token_id=3,tie_word_embeddings=True)).save_pretrained(base)
    write_jsonl([{'id':str(i),'messages':[{'role':'user','content':'甲'+str(i)},{'role':'assistant','content':'乙丙'}]} for i in range(4)],work/'sft.jsonl')
    write_jsonl([{'id':str(i),'prompt':'甲'+str(i),'chosen':'乙丙','rejected':'丁丙'} for i in range(4)],work/'pref.jsonl')
    environment=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1')
    runner=LoggedRunner(ROOT,work/'runs/tiny',environment,180);observations={}
    for stage in ('sft','dpo'):
        destination=work/'training'/stage
        cfg={'model':str(base if stage=='sft' else work/'training/sft/merged'),'data':str(work/('sft.jsonl' if stage=='sft' else 'pref.jsonl')),
            'out_dir':str(destination),'seed':42,'dtype':'float32','attn_implementation':'sdpa',
            'peft':{'r':2,'lora_alpha':4,'lora_dropout':0.,'target_modules':['q_proj','v_proj']},
            'train':{'use_cpu':True,'bf16':False,'fp16':False,'per_device_train_batch_size':1,'gradient_accumulation_steps':2,
                'learning_rate':1e-3,'logging_steps':1,'save_strategy':'steps','save_steps':2,'save_total_limit':2,
                'gradient_checkpointing':False,'report_to':[],'disable_tqdm':True}}
        cfg[stage]={'max_length':256,'packing':False,'assistant_only_loss':True,'dataset_num_proc':None} if stage=='sft' else {
            'max_length':256,'beta':.1,'loss_type':['sigmoid'],'loss_weights':[1.],'precompute_ref_log_probs':True}
        path=work/'configs'/(stage+'.yaml');path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(yaml.safe_dump(cfg,allow_unicode=True),encoding='utf-8')
        job={'name':stage,'stage':stage,'steps':4,'resume_smoke':True}
        train_job(job,work,sys.executable,runner,0)
        # A completed rerun must verify exports without adding optimizer work.
        train_job(job,work,sys.executable,runner,0)
        calls=[json.loads(p.read_text(encoding='utf-8')) for p in (destination/'telemetry').glob('*.json')]
        self_steps=sorted(c['executed_optimizer_steps'] for c in calls)
        assert self_steps==[2,2],calls
        observations[stage]={'executed_optimizer_steps':self_steps,'processed_examples':sorted(c['processed_examples'] for c in calls),
            'completed_rerun_added_training_calls':False}
    # Repair final exports without an optimizer update. Existing exports are preserved under .previous-*.
    runner.step('repair-dpo-final-export',[sys.executable,'scripts/reading_checks.py','export','--config',str(work/'configs/dpo.yaml'),
        '--checkpoint',str(work/'training/dpo/checkpoint-4')])
    runner.step('verify-repaired-export',[sys.executable,'scripts/cloud_checks.py','export',str(work/'training/dpo'),str(work/'training/dpo/checkpoint-4')])
    eval_data=work/'eval.jsonl';write_jsonl([{'id':str(i),'group_id':str(i),'prompt_hash':'p'+str(i),
        'source_name':source,'messages':[{'role':'user','content':'甲'+str(i)}],'answers':['乙丙']} for i,source in enumerate(('cmrc2018','drcd'))],eval_data)
    plan={'schema_version':1,'split':'synthetic_cpu_smoke','data':str(eval_data),'seed':42,'max_new_tokens':8,'max_input_tokens':256,'bootstrap':20,
        'models':[{'label':'base','model':str(base),'remote':False}]+[
            {'label':stage,'model':str(work/'training'/stage/'merged'),'remote':False} for stage in ('sft','dpo')],
        'comparisons':[['base','sft'],['sft','dpo']]}
    plan_path=work/'plan.json';write_json(plan_path,plan)
    command=[sys.executable,'scripts/eval_suite.py','run','--plan',str(plan_path),'--output',str(work/'validation'),'--device','cpu','--no-plots']
    runner.step('generate-tiny',command);runner.step('cached-tiny',command)
    runner.step('source-aware-report',[sys.executable,'scripts/report_reading_session.py','--output-root',str(work),'--evaluation',str(work/'validation')])
    report=work/'validation/source-report'
    result=json.loads((report/'reading-summary.json').read_text(encoding='utf-8'))
    assert len(result['by_source'])==3 and all(len(s)==2 for s in result['by_source'].values())
    assert (report/'reading_report.html').is_file() and 'data:image/png;base64' in (report/'reading_report.html').read_text(encoding='utf-8')
    verification={'scope':'Tiny RANDOM CPU models, synthetic two-row evaluation; not real 1.5B quality evidence',
        'new_runner_training_and_resume':observations,'final_export_repair_without_optimizer_updates':True,
        'actual_generation_models':3,'rows_per_model':2,'source_breakdowns':2,'cached_prediction_rerun':True,
        'offline_html_images_embedded':True}
    write_json(work/'verification.json',verification);print(json.dumps({'work':str(work),'verification':verification},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
