"""Quality-session restore, immutable configuration and result helpers."""
import copy
import hashlib
import html
import json
from pathlib import Path
import shutil
import zipfile

from archive_evidence import inspect_entries,readonly_without_writer,signature,verify_archive
from backup_run import pack
from data_contracts import ROOT,digest,file_sha256,require
from training_runtime import write_json
from memory_runtime import configure_batches

IDENTITY=ROOT/'results/2026-10-17-reading-hans-run/model-identity-contract.json'


def immutable(path,value):
    path=Path(path)
    if path.exists():require(json.loads(path.read_text(encoding='utf8'))==value,'Contract changed; choose a new --output-root: '+str(path))
    else:write_json(path,value)


def verify_models(root):
    root=Path(root).resolve();contract=json.loads(IDENTITY.read_text(encoding='utf8'));result={}
    for stage in ('sft','dpo'):
        folder=root/'training'/stage/'merged';weight=folder/'model.safetensors'
        require(weight.is_file(),'Missing old model: '+str(weight))
        require(file_sha256(weight)==contract['merged_weight_sha256'][stage],'Old model SHA mismatch: '+stage)
        require(file_sha256(folder/'tokenizer.json')==contract['tokenizer_sha256'],'Tokenizer differs')
        result[stage]=str(folder)
    require((root/'training/sft/adapter/adapter_model.safetensors').is_file(),'Original SFT adapter required for parity diagnostic')
    result['sft_adapter']=str(root/'training/sft/adapter');return result


def restore_models(archive,destination,receipt_path):
    """Verify whole archive, restore only old SFT/DPO merged + SFT adapter (~6 GiB)."""
    archive=Path(archive);destination=Path(destination).resolve();receipt_path=Path(receipt_path)
    require(destination.is_relative_to(ROOT/'outputs'),'Restore must stay under outputs/')
    receipt=json.loads(receipt_path.read_text(encoding='utf8')) if receipt_path.exists() else None
    # Local previously verified source can be reused if its complete signature matches.
    cached=ROOT/'outputs/reading-hans-model-verification.json'
    if receipt is None and cached.exists():receipt=json.loads(cached.read_text(encoding='utf8'))
    if not receipt or receipt.get('signature')!=signature(archive):receipt=verify_archive(archive,'models')
    require(receipt.get('full_crc_and_member_sha256') is True,'Full archive verification missing')
    write_json(receipt_path,receipt)
    contract=json.loads(IDENTITY.read_text(encoding='utf8'));inventory={r['path']:r for r in receipt['inventory']}
    prefix='outputs/reading-hans-session/'
    for stage in ('sft','dpo'):
        require(inventory[prefix+'training/'+stage+'/merged/model.safetensors']['sha256']==contract['merged_weight_sha256'][stage],
            'Archive belongs to different model run')
    prefixes=[prefix+'training/sft/merged/',prefix+'training/dpo/merged/',prefix+'training/sft/adapter/']
    selected=[(name,row) for name,row in inventory.items() if any(name.startswith(p) for p in prefixes)]
    required=sum(row['bytes'] for name,row in selected if not (destination/name[len(prefix):]).exists())
    require(shutil.disk_usage(ROOT).free>required+2*2**30,'Not enough free disk for selected restore')
    before=signature(archive)
    with readonly_without_writer(archive) as h,zipfile.ZipFile(h) as z:
        inspect_entries(z)
        for name,row in selected:
            target=destination/name[len(prefix):]
            if target.exists():require(file_sha256(target)==row['sha256'],'Existing restored file differs');continue
            target.parent.mkdir(parents=True,exist_ok=True);partial=target.with_name(target.name+'.partial')
            require(not partial.exists(),'Interrupted restore preserved; use a new output root: '+str(partial))
            sha=hashlib.sha256()
            with z.open(name) as source,partial.open('xb') as output:
                while block:=source.read(8*2**20):sha.update(block);output.write(block)
            require(sha.hexdigest()==row['sha256'],'Restored member SHA mismatch');partial.replace(target)
        require(signature(archive)==before,'Archive changed during restore')
    return verify_models(destination)


def training_config(output,name,stage,model,plan,*,fixed=False,micro=False,learning_rate=None,revision=None):
    import yaml
    cfg=yaml.safe_load((ROOT/f'configs/mini_zh_{stage}.yaml').read_text(encoding='utf8'))
    cfg.update(model=str(model),out_dir=str(output/'training'/name),seed=plan['seed'])
    cfg.pop('model_revision',None)
    if revision:cfg['model_revision']=revision
    cfg['data']=str(output/'samples/micro_train.jsonl') if micro else str(ROOT/plan['data_dir']/('sft_train.jsonl' if stage=='sft' else 'pref_train.jsonl'))
    cfg['eval_data']=str(ROOT/plan['data_dir']/('sft_validation.jsonl' if stage=='sft' else 'pref_validation.jsonl'))
    cfg['train'].update(learning_rate=learning_rate,logging_steps=8,eval_steps=96,save_steps=96,save_total_limit=2)
    if fixed:cfg['peft']['trainable_token_indices']=[plan['micro_gate']['eos_token_id']]
    if micro:
        cfg.pop('eval_data');cfg['train'].update(eval_strategy='no',save_steps=32,learning_rate=plan['micro_learning_rate'],
            lr_scheduler_type='constant',warmup_ratio=0.,per_device_train_batch_size=2,gradient_accumulation_steps=2)
        cfg['peft']['lora_dropout']=0.
    if stage=='dpo':cfg.update(save_frac=.25,save_total_limit=2)
    configure_batches(cfg,plan.get('memory_profile'),stage,micro)
    immutable(output/'configs'/(name+'.yaml'),cfg)  # JSON is a strict YAML subset, accepted by safe_load.
    return cfg


def backups(output,mode,stamp,*,data_dir=None,fresh=False):
    results=ROOT.parent/('quality-results-'+stamp+'.zip');pack(ROOT,results,result_root=output)
    receipt={'results':str(results),'models':None,'models_error':None,
        'source_model_backup_required':not fresh,'instance_shutdown_automatic':False}
    if mode=='full' and (output/'training').exists():
        folders=[output/'training',output/'configs',Path(data_dir) if data_dir else ROOT/'data/reading_zh_hans_v2']
        needed=sum(p.stat().st_size for folder in folders for p in folder.rglob('*') if p.is_file())
        if shutil.disk_usage(ROOT).free<=needed+2*2**30:
            receipt['models_error']='Insufficient disk; small results saved, preserve training folders and original model ZIP'
        else:
            full=ROOT.parent/('quality-models-'+stamp+'.zip')
            try:
                pack(ROOT,full,includes=[p.relative_to(ROOT).as_posix() for p in folders]);receipt['models']=str(full)
            except Exception as exc:receipt['models_error']=str(exc)
    write_json(output/'backup-receipt.json',receipt);return receipt


def report(output,state):
    text='# EOS 诊断与质量门执行记录\n\n'
    text+='状态：`'+state['status']+'`。本流程不自动关机。'
    text+=('本轮从固定 Base 重训，使用修复后的 v3 数据。历史测试集已参与编辑，本流程不生成其预测，另需独立验收集。' if state.get('fresh_base_start') else '最终 512 题保持封存。')+'\n\n'
    text+='## 质量门\n\n| 关卡 | 通过 | n | 整段 EM % | 自然停止比例 | 非空比例 | 重复度 |\n|---|---|---:|---:|---:|---:|---:|\n'
    for name,gate in state.get('gates',{}).items():
        m=gate['metrics'];text+=f"| {name} | {gate['passed']} | {m['n']} | {m['em_percent']:.2f} | {m['natural_stop_rate']:.4f} | {m['nonempty_rate']:.4f} | {m['mean_repetition']:.4f} |\n"
    text+='\n小样本训练题只检查能否过拟合，不能代表泛化准确率。验证门是预先声明的工程验收标准；修改标准须新建输出目录。\n\n'
    if state.get('error'):text+='错误：`'+state['error'].replace('`','')+'`\n\n'
    text+='## 解释和下一步\n\n'
    if state.get('quality_mode')=='report':
        text+='本轮执行完整实验。微型实验和 SFT 的质量指标低于阈值时，记录警告并继续正式 SFT、两组 DPO 和统一验证，保留实际成绩。数据完整性、运行时和 adapter/merged 序列化一致性失败时，停止后续训练并保存已有证据。\n\n'
    else:
        text+='若微型修复失败：保留 raw token、EOS 概率、实际标签和两组训练曲线，先检查是否开放了目标 EOS 行及它是否更新，勿继续 DPO。若 SFT 验证失败：检查结束能力和问答正确性，分别试学习率或训练轮数，每次只改一个因素。若序列化一致性失败：先检查 adapter 起点和 BF16 合并差异。\n\n'
    text+='通过后执行两组低学习率 DPO 和统一 256 题验证。若 DPO 降分，保留 SFT 为当前候选，检查偏好负例质量，不以 teacher-forced 排序准确率代替生成质量。未执行的阶段没有成绩。\n\n'
    text+='机器可读证据：session-state.json、gates/*.json、probes/*/summary.json、teacher-eos.json、predictions-*.jsonl、training/*/actual_batch_report.json、runs/*/summary.json；统一验证图和置信区间位于 validation/。\n'
    (output/'DIAGNOSIS.md').write_text(text,encoding='utf8',newline='\n')
    (output/'diagnosis.html').write_text('<!doctype html><meta charset="utf-8"><title>EOS 诊断</title><style>body{max-width:1100px;margin:40px auto;font:16px/1.7 sans-serif}pre{white-space:pre-wrap}</style><pre>'+html.escape(text)+'</pre>',encoding='utf8')
    write_json(output/'session-state.json',state)


if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--archive',type=Path);ap.add_argument('--destination',type=Path)
    ap.add_argument('--receipt',type=Path);ap.add_argument('--model-root',type=Path);ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    if args.archive:
        require(args.destination and args.receipt,'Archive restore requires destination and receipt')
        result=restore_models(args.archive,args.destination,args.receipt)
    else:require(args.model_root is not None,'Model root missing');result=verify_models(args.model_root)
    write_json(args.output,result)
