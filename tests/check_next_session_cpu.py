"""Optional real CPU integration of observers, recovery and three-model evaluation.

Tiny random Qwen weights only. This is NOT the trained 1.5B model or a quality experiment.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from data_contracts import write_jsonl
from training_runtime import write_json


def main():
    import torch,yaml
    from tokenizers import Tokenizer,decoders,models,pre_tokenizers
    from transformers import PreTrainedTokenizerFast,Qwen2Config,Qwen2ForCausalLM
    torch.set_num_threads(1);work=ROOT/'outputs'/('next-session-cpu-smoke-'+uuid.uuid4().hex[:8]);work.mkdir(parents=True)
    vocab={'<unk>':0,'<|im_start|>':1,'<|im_end|>':2,'<|endoftext|>':3}
    vocab.update({v:i+4 for i,v in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))})
    backend=Tokenizer(models.BPE(vocab,merges=[],unk_token='<unk>'));backend.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False);backend.decoder=decoders.ByteLevel()
    tokenizer=PreTrainedTokenizerFast(tokenizer_object=backend,unk_token='<unk>',eos_token='<|im_end|>',pad_token='<|endoftext|>',additional_special_tokens=['<|im_start|>','<|im_end|>','<|endoftext|>'])
    base=work/'base';tokenizer.save_pretrained(base);torch.manual_seed(42)
    Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tokenizer),hidden_size=32,intermediate_size=64,num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=1,max_position_embeddings=512,eos_token_id=2,pad_token_id=3,tie_word_embeddings=True)).save_pretrained(base)
    write_jsonl([{'id':str(i),'messages':[{'role':'user','content':'甲'+str(i)},{'role':'assistant','content':'乙丙'}]} for i in range(4)],work/'sft.jsonl')
    write_jsonl([{'id':str(i),'prompt':'甲'+str(i),'chosen':'乙丙','rejected':'丁丙'} for i in range(4)],work/'pref.jsonl')
    environment=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1')
    def run(name,command):
        log=work/(name+'.log')
        with log.open('w',encoding='utf-8') as f:r=subprocess.run([sys.executable,*command],cwd=ROOT,env=environment,stdout=f,stderr=subprocess.STDOUT,timeout=180)
        if r.returncode:raise RuntimeError(log.read_text(encoding='utf-8'))
    observations={}
    for stage in ('sft','dpo'):
        output=work/(stage+'-run')
        cfg={'model':str(base if stage=='sft' else work/'sft-run/merged'),'data':str(work/('sft.jsonl' if stage=='sft' else 'pref.jsonl')),
            'seed':42,'dtype':'float32','attn_implementation':'sdpa','peft':{'r':2,'lora_alpha':4,'lora_dropout':0.0,'target_modules':['q_proj','v_proj']},
            'train':{'use_cpu':True,'bf16':False,'fp16':False,'max_steps':4,'per_device_train_batch_size':1,'gradient_accumulation_steps':2,'learning_rate':1e-3,
                'warmup_ratio':0.0,'logging_steps':1,'save_strategy':'steps','save_steps':2,'save_total_limit':4,'gradient_checkpointing':False,'report_to':[],'disable_tqdm':True}}
        cfg[stage]={'max_length':256,'packing':False,'assistant_only_loss':True,'dataset_num_proc':None} if stage=='sft' else {'max_length':256,'beta':0.1,'loss_type':['sigmoid'],'loss_weights':[1.0],'precompute_ref_log_probs':True}
        path=work/(stage+'.yaml');path.write_text(yaml.safe_dump(cfg,allow_unicode=True),encoding='utf-8')
        prefix=['scripts/observed_entry.py','train','--stage',stage,'--telemetry',str(work/(stage+'-process.json')),'--','--config',str(path),'--out_dir',str(output),'--merge']
        run(stage+'-stop',prefix+['--stop_after_steps','2'])
        run(stage+'-resume',prefix+['--resume_from_checkpoint','latest'])
        rows=[json.loads(p.read_text(encoding='utf-8')) for p in (output/'telemetry').glob('*.json')]
        rows.sort(key=lambda r:r['restored_start_global_step'])
        assert [r['executed_optimizer_steps'] for r in rows]==[2,2],rows
        assert [r['processed_examples'] for r in rows]==[4,4],rows
        assert [r['successful_microbatches'] for r in rows]==[4,4],rows
        assert [r['restored_start_global_step'] for r in rows]==[0,2],rows
        for row in rows:
            reconstructed=row['framework_metrics']['train_loss']*row['final_global_step']/row['executed_optimizer_steps']
            assert abs(reconstructed-row['returned_loss_per_executed_step'])<1e-6,row
        observations[stage]={'segments':2,'gradient_accumulation_steps':2,'executed_optimizer_steps':[2,2],'processed_examples':[4,4],
            'returned_step_loss_matches_segment_reconstruction':True,
            'sft_supervised_tokens':sum(r['tokens'].get('sft_supervised_tokens',0) for r in rows)}
    eval_data=work/'eval.jsonl'
    write_jsonl([{'id':str(i),'group_id':str(i),'prompt_hash':'p'+str(i),'messages':[{'role':'user','content':'甲'+str(i)}],'answers':['乙丙']} for i in range(2)],eval_data)
    plan={'schema_version':1,'split':'synthetic_cpu_smoke','data':str(eval_data),'seed':42,'max_new_tokens':8,'max_input_tokens':256,'bootstrap':100,
        'models':[{'label':'base','model':str(base),'remote':False},{'label':'sft','model':str(work/'sft-run/merged'),'remote':False},{'label':'dpo','model':str(work/'dpo-run/merged'),'remote':False}],
        'comparisons':[['base','sft'],['sft','dpo']]}
    plan_path=work/'plan.json';write_json(plan_path,plan)
    command=['scripts/eval_suite.py','run','--plan',str(plan_path),'--output',str(work/'evaluation'),'--device','cpu','--no-plots']
    run('evaluate',command);run('evaluate-cached',command)
    reused=work/'evaluation-reused'
    run('reuse-evaluation',['scripts/eval_suite.py','run','--plan',str(plan_path),'--output',str(reused),'--device','cpu','--no-plots','--reuse-from',str(work/'evaluation')])
    summary=json.loads((work/'evaluation/summary.json').read_text(encoding='utf-8'))
    assert summary['status']=='complete' and summary['n']==2 and len(summary['models'])==3
    for label in ('base','sft','dpo'):
        assert len((work/'evaluation'/f'{label}.jsonl').read_text(encoding='utf-8').splitlines())==2
        assert len(list((work/'evaluation'/(label+'.runtime-segments')).glob('*.json')))==2
        assert (work/'evaluation'/f'{label}.jsonl').read_bytes()==(reused/f'{label}.jsonl').read_bytes()
    candidate_data=work/'candidate-data.jsonl'
    write_jsonl([{'id':'fixture-'+str(i),'source_split':'train','prompt_hash':'cp'+str(i),'prompt':[{'role':'user','content':'甲'+str(i)}],
        'chosen':[{'role':'assistant','content':'乙丙'}],'rejected':[{'role':'assistant','content':'丁丙'}],'gold_answers':['乙丙']} for i in range(2)],candidate_data)
    candidates=['scripts/observed_entry.py','candidates','--telemetry',str(work/'candidates/process.json'),'--','--model',str(work/'sft-run/merged'),
        '--data',str(candidate_data),'--output',str(work/'candidates/candidates.jsonl'),'--count','2','--limit','2','--max-new-tokens','8','--device','cpu']
    run('candidates',candidates);run('candidates-cached',candidates)
    candidate_summary=json.loads((work/'candidates/candidate-summary.json').read_text(encoding='utf-8'))
    assert candidate_summary['candidates']==4
    result={'scope':'Tiny RANDOM CPU models and synthetic two-row QA; engineering only, no real 1.5B quality scores',
        'training_recovery':observations,'generation_models':3,'rows_per_model':2,'repeated_run_prediction_rows_unchanged':True,
        'cross_suite_cache_bytes_identical':True,'sampled_training_candidates':4,'candidate_rerun_did_not_duplicate':True,
        'report_files_present':all((work/'evaluation'/n).is_file() for n in ('summary.json','REPORT.md','report.html','predictions-and-errors.csv'))}
    write_json(work/'verification.json',result);print(json.dumps({'work':str(work),'verification':result},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
