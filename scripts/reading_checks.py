#!/usr/bin/env python
"""GPU-environment configuration/token checks and checkpoint-only export repair."""
import argparse
import copy
import json
from pathlib import Path
import shutil
import uuid

from data_contracts import ROOT, file_sha256, read_jsonl, require
from training_runtime import write_json


def configurations(plan, output):
    import yaml
    output = Path(output).resolve(); records = []
    require(output.is_relative_to(ROOT/'outputs'), 'Reading output must stay inside outputs/')
    for job in plan['training']:
        stage, name = job['stage'], job['name']
        cfg = yaml.safe_load((ROOT/f'configs/mini_zh_{stage}.yaml').read_text(encoding='utf-8'))
        cfg['data'] = f"{plan['data_dir']}/{'sft' if stage == 'sft' else 'pref'}_train.jsonl"
        cfg['eval_data'] = f"{plan['data_dir']}/{'sft' if stage == 'sft' else 'pref'}_validation.jsonl"
        cfg['out_dir'] = str(output/'training'/name)
        cfg['train'].update(logging_steps=8, eval_steps=96, save_total_limit=2)
        cfg['train']['learning_rate'] = job['learning_rate']
        if stage == 'sft':
            cfg['model'] = plan['base_model']; cfg['model_revision'] = plan['base_revision']
            cfg['train'].update(save_steps=96)
        else:
            cfg['model'] = str(output/'training/sft/merged'); cfg.pop('model_revision', None)
            cfg['save_total_limit'] = 2; cfg['save_frac'] = .25
        text = yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False)
        path = output/'configs'/(name+'.yaml'); path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists(): require(path.read_text(encoding='utf-8') == text, 'Generated config changed; choose a new output root')
        else: path.write_text(text, encoding='utf-8', newline='\n')
        records.append({'name': name, 'path': str(path), 'sha256': file_sha256(path)})
    write_json(output/'configs/training-configs.json', records)
    return records


def token_checks(plan, destination, tokenizer_path=None):
    from transformers import AutoTokenizer
    from chat_contract import configure_tokenizer, validate_tokenized_rows
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path or plan['base_model'],
        revision=None if tokenizer_path else plan['base_revision'], trust_remote_code=False)
    configure_tokenizer(tokenizer); reports = {}
    manifest = json.loads((ROOT/plan['data_dir']/'manifest.json').read_text(encoding='utf-8'))
    for filename, spec in manifest['files'].items():
        rows = read_jsonl(ROOT/plan['data_dir']/filename, spec['kind'])
        reports[filename] = validate_tokenized_rows(tokenizer, rows, spec['kind'], plan['max_input_tokens'], True)
    write_json(destination, {'base_revision': plan['base_revision'], 'template_file_sha256': file_sha256(ROOT/'templates/qwen_chat.jinja'),
        'data_manifest_sha256': file_sha256(ROOT/plan['data_dir']/'manifest.json'), 'reports': reports,
        'scope': 'Actual tokenizer on all six datasets; rejects truncation; no model weights loaded'})
    return reports


def export_checkpoint(config, checkpoint):
    import yaml
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    from chat_contract import configure_tokenizer
    from common import from_pretrained_dtype_kwargs
    cfg = yaml.safe_load(Path(config).read_text(encoding='utf-8')); output = Path(cfg['out_dir']).resolve()
    checkpoint = Path(checkpoint).resolve()
    require(output.is_relative_to(ROOT/'outputs') and checkpoint.parent == output, 'Export repair outside selected output')
    state = json.loads((checkpoint/'trainer_state.json').read_text(encoding='utf-8'))
    require(state['global_step'] == state['max_steps'], 'Only final checkpoints can be exported without training')
    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint), trust_remote_code=False)
    base = AutoModelForCausalLM.from_pretrained(cfg['model'], revision=cfg.get('model_revision'),
        attn_implementation=cfg.get('attn_implementation','sdpa'),
        **from_pretrained_dtype_kwargs(AutoModelForCausalLM,cfg.get('dtype','bfloat16')))
    configure_tokenizer(tokenizer,base)
    model = PeftModel.from_pretrained(base,str(checkpoint)); temporary = output/('.export-'+uuid.uuid4().hex[:8])
    model.save_pretrained(temporary/'adapter'); tokenizer.save_pretrained(temporary/'adapter')
    # PEFT reload may reorder target_modules (a set). Preserve the exact authoritative
    # checkpoint config and safe adapter bytes instead of round-tripping their serialization.
    for name in ('adapter_config.json','adapter_model.safetensors'):
        shutil.copyfile(checkpoint/name,temporary/'adapter'/name)
    merged = model.merge_and_unload(); merged.config.use_cache = True
    merged.save_pretrained(temporary/'merged'); tokenizer.save_pretrained(temporary/'merged')
    for name in ('adapter','merged'):
        target = output/name
        if target.exists(): target.rename(output/(name+'.previous-'+uuid.uuid4().hex[:8]))
        (temporary/name).rename(target)
    temporary.rmdir()
    write_json(output/'export-repair.json', {'checkpoint':str(checkpoint),'global_step':state['global_step'],
        'optimizer_updates_executed':0,'scope':'Re-exported final adapter/merged only; old partial exports preserved'})


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('command',choices=['configs','tokens','export'])
    ap.add_argument('--plan',type=Path,default=ROOT/'configs/reading_session.json'); ap.add_argument('--output-root',type=Path)
    ap.add_argument('--output',type=Path); ap.add_argument('--tokenizer'); ap.add_argument('--config'); ap.add_argument('--checkpoint')
    a=ap.parse_args()
    if a.command=='export': export_checkpoint(a.config,a.checkpoint); return
    plan=json.loads(a.plan.read_text(encoding='utf-8'))
    result=configurations(plan,a.output_root) if a.command=='configs' else token_checks(plan,a.output,a.tokenizer)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__': main()
