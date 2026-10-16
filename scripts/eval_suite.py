#!/usr/bin/env python
"""Fair Base/SFT/DPO generation suite and dependency-light result aggregation."""
import argparse
import base64
import csv
import html
import importlib.util
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import subprocess
import shutil
import sys
from datetime import datetime, timezone

from data_contracts import ROOT, digest, file_sha256, read_jsonl, require
from training_runtime import write_json


def scorer():
    spec=importlib.util.spec_from_file_location('mini_evaluation',ROOT/'scripts/06_eval_mini.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def validate_plan(plan):
    require(plan.get('schema_version')==1,'Unsupported evaluation plan')
    require(plan.get('max_new_tokens',0)>0 and plan.get('max_input_tokens',0)>0,'Invalid token limits')
    labels=[m['label'] for m in plan['models']]
    require(len(labels)>=2 and len(labels)==len(set(labels)),'Duplicate/missing model labels')
    import re
    require(all(re.fullmatch(r'[a-z][a-z0-9_-]*',label) for label in labels),'Unsafe model label')
    for model in plan['models']:
        if model.get('remote'):
            require(re.fullmatch(r'[0-9a-f]{40}',model.get('revision','')),'Remote model must use full commit SHA')
    return plan


def recover_partial_tail(path):
    """Preserve the original bytes, repair only an interrupted final JSONL record."""
    path=Path(path)
    if not path.exists() or not path.stat().st_size:return
    data=path.read_bytes();lines=data.splitlines(keepends=True)
    for index,line in enumerate(lines):
        try:json.loads(line.decode('utf-8'))
        except (ValueError,UnicodeDecodeError):
            require(index==len(lines)-1 and not line.endswith(b'\n'),'Corruption inside predictions; preserve and inspect the file')
            backup=path.with_name(path.name+'.interrupted-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
            backup.write_bytes(data)
            path.write_bytes(b''.join(lines[:index]));return
    if lines and not lines[-1].endswith(b'\n'):
        with path.open('ab') as handle:handle.write(b'\n')


def contract(plan,root,model_root,data,device):
    packages={}
    for name in ('torch','transformers','tokenizers','safetensors'):
        try:packages[name]=version(name)
        except PackageNotFoundError:packages[name]='unavailable'
    return {'schema_version':1,'plan_sha256':digest(plan),'data_sha256':file_sha256(data),
        'template_sha256':file_sha256(root/'templates/qwen_chat.jinja'),
        'template_contract_sha256':digest((root/'templates/qwen_chat.jinja').read_text(encoding='utf-8')),'device':device,
        'model_root':str(model_root.resolve()),'packages':packages,
        'resolved_models':{m['label']:m['model'] if m.get('remote') else str((model_root/m['model']).resolve()) for m in plan['models']},
        'answer_review_sha256':file_sha256(root/'configs/eval_answer_review.json'),
        'generation_code':{n:file_sha256(root/'scripts'/n) for n in ('06_eval_mini.py','observed_entry.py','eval_suite.py')}}


def seed_cache(source,output,plan,current):
    source=Path(source);previous=json.loads((source/'suite_contract.json').read_text(encoding='utf-8'))
    previous_plan=json.loads((source/'plan.json').read_text(encoding='utf-8'))
    for key in ('data_sha256','template_contract_sha256','device','packages','generation_code'):
        require(previous[key]==current[key],f'Reuse cache differs: {key}')
    for key in ('seed','max_new_tokens','max_input_tokens'):
        require(previous_plan[key]==plan[key],f'Reuse decoding differs: {key}')
    for model in plan['models']:
        label=model['label']
        if label not in previous['resolved_models']:continue
        require(previous['resolved_models'][label]==current['resolved_models'][label],'Reuse model identity differs')
        for suffix in ('.jsonl','.meta.json'):
            target=output/(label+suffix)
            if not target.exists():shutil.copy2(source/(label+suffix),target)


def run_suite(plan,output,model_root,python=sys.executable,device='cuda',invoke=None,root=ROOT,reuse_from=None):
    validate_plan(plan);output=Path(output);root=Path(root);model_root=Path(model_root)
    output.mkdir(parents=True,exist_ok=True)
    data=root/plan['data'];read_jsonl(data,'eval')
    current=contract(plan,root,model_root,data,device)
    saved=output/'suite_contract.json'
    if saved.exists():require(json.loads(saved.read_text(encoding='utf-8'))==current,'Suite contract changed; use a new output directory')
    else:write_json(saved,current)
    write_json(output/'plan.json',plan)
    if reuse_from:seed_cache(reuse_from,output,plan,current)
    invoke=invoke or (lambda name,cmd:subprocess.run(cmd,cwd=root,check=True))
    for model in plan['models']:
        label=model['label'];prediction=output/f'{label}.jsonl'
        meta=prediction.with_suffix('.meta.json')
        if prediction.exists():require(meta.is_file(),'Predictions lack metadata; refusing to mix runs')
        recover_partial_tail(prediction)
        source=model['model'] if model.get('remote') else str((model_root/model['model']).resolve())
        if not model.get('remote'):
            require((Path(source)/'config.json').is_file(),f'Merged model missing: {source}; restore the original backup or set --model-root')
        cmd=[str(python),'scripts/observed_entry.py','eval','--telemetry',str(output/f'{label}.runtime.json'),'--',
            'generate','--model',source,'--data',str(data),'--output',str(prediction),'--device',device,
            '--max_new_tokens',str(plan['max_new_tokens']),'--max_input_tokens',str(plan['max_input_tokens']),'--seed',str(plan['seed'])]
        if model.get('remote'):cmd+=['--revision',model['revision']]
        if meta.exists():cmd+=['--resume']
        print('[model] '+label,flush=True);invoke('generate-'+label,cmd)
    return aggregate(output)


def safe_csv(path,rows):
    def safe(value):
        if isinstance(value,str) and value.startswith(('=','+','-','@','\t','\r')):return "'"+value
        return value
    with Path(path).open('w',encoding='utf-8-sig',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader()
        writer.writerows({k:safe(v) for k,v in row.items()} for row in rows)


def offline_html(text,folder,title):
    """Use Markdown when available; keep stdlib-only checks functional without it."""
    try:
        import markdown
        import re
        body=markdown.markdown(text,extensions=['tables','fenced_code'])
        def embed(match):
            path=(Path(folder)/match[1]).resolve()
            require(path.is_relative_to(Path(folder).resolve()) and path.suffix=='.png','Unexpected report image')
            return 'src="data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode()+'"'
        body=re.sub(r'src="([^"]+)"',embed,body)
    except ImportError:body='<pre>'+html.escape(text)+'</pre>'
    return '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+html.escape(title)+'</title><style>body{max-width:1150px;margin:40px auto;padding:20px;font:16px/1.8 "Microsoft YaHei",sans-serif;color:#21384b}table{border-collapse:collapse;display:block;overflow:auto}td,th{border:1px solid #ccd6df;padding:10px}th{background:#edf4f8}pre{white-space:pre-wrap;overflow-wrap:anywhere}img{max-width:100%;height:auto}h1,h2{color:#1d5478}h2{margin-top:36px}</style>'+body+'</html>'


def aggregate(output,root=ROOT):
    output=Path(output);plan=validate_plan(json.loads((output/'plan.json').read_text(encoding='utf-8')))
    saved=json.loads((output/'suite_contract.json').read_text(encoding='utf-8'))
    data_path=Path(root)/plan['data'];data=read_jsonl(data_path,'eval');require(file_sha256(data_path)==saved['data_sha256'],'Evaluation data changed')
    evaluation=scorer();reports={};details=[];metas={};secondary={}
    policy_path=Path(root)/'configs/eval_answer_review.json'
    require(file_sha256(policy_path)==saved['answer_review_sha256'],'Answer review policy changed')
    policy=json.loads(policy_path.read_text(encoding='utf-8'))
    reviewed=None
    if plan['split']=='validation' and saved['data_sha256']==policy['data_sha256']:
        reviewed=json.loads(json.dumps(data))
        for row in reviewed:
            change=policy['changes'].get(row['id'])
            if change:
                require(row['answers']==change['original'],'Answer review source differs')
                row['answers']=change['reviewed']
    for model in plan['models']:
        label=model['label'];meta=json.loads((output/f'{label}.meta.json').read_text(encoding='utf-8'))
        require(meta['data_sha256']==saved['data_sha256'] and meta['seed']==plan['seed'],'Prediction data/seed differs')
        require(meta['template']['template_sha256']==saved['template_contract_sha256'],'Prediction chat template differs from suite contract')
        require(meta['decoding']=={'do_sample':False,'max_new_tokens':plan['max_new_tokens'],'max_input_tokens':plan['max_input_tokens']},'Decoding differs')
        expected=saved['resolved_models'][label]  # portable across Linux collection / Windows analysis
        require(meta['model']==expected and meta['revision']==model.get('revision'),'Model identity differs from plan')
        predictions=read_jsonl(output/f'{label}.jsonl')
        for row in predictions:
            require(row.get('finish_reason') in ('stop','length'),'Missing/unknown generation termination reason')
            require(type(row.get('output_tokens')) is int and 0<row['output_tokens']<=plan['max_new_tokens'],'Invalid generated token count')
        report=evaluation.score_report(data,predictions,plan['seed'],plan['bootstrap'])
        reports[label]=report;metas[label]=meta
        if reviewed:
            secondary[label]=evaluation.score_report(reviewed,predictions,plan['seed'],plan['bootstrap'])
            write_json(output/f'{label}-answer-review-scores.json',secondary[label])
        write_json(output/f'{label}-scores.json',report)
        for gold,row in zip(data,report['per_question']):
            details.append({'model':label,'id':row['id'],'group_id':row['group_id'],'question':gold['messages'][-1]['content'],
                'answers':json.dumps(row['answers'],ensure_ascii=False),'output':row['output'],
                'em':row['em'],'char_f1':row['char_f1'],'finish_reason':row['finish_reason'],
                'automatic_category':'empty' if not row['output'].strip() else 'length_limit' if row['finish_reason']=='length'
                    else 'exact_match' if row['em'] else 'partial_overlap' if row['char_f1'] else 'no_overlap',
                'human_review_notes':''})
    templates=[m['template'] for m in metas.values()]
    require(all(t==templates[0] for t in templates),'Model chat templates differ')
    comparisons=[]
    for left,right in plan['comparisons']:
        require(left in reports and right in reports,'Comparison references unknown model')
        paired=[{'group_id':a['group_id'],'em':b['em']-a['em'],'char_f1':b['char_f1']-a['char_f1']}
                for a,b in zip(reports[left]['per_question'],reports[right]['per_question'])]
        row={'left':left,'right':right,'direction':'right_minus_left','n':len(paired)}
        for key in ('em','char_f1'):
            row[key+'_delta_points']=sum(r[key] for r in paired)/len(paired)*100
            row[key+'_delta_ci95']=evaluation.bootstrap(paired,key,plan['seed'],plan['bootstrap'])
        comparisons.append(row)
    summary={'status':'complete','scope':'Actual independent greedy generation; custom EM/character F1, not official CMRC or preference win rate',
        'split':plan['split'],'n':len(data),'data_sha256':saved['data_sha256'],'metric_version':evaluation.METRIC_VERSION,
        'models':{label:{k:v for k,v in report.items() if k!='per_question'} for label,report in reports.items()},
        'comparisons':comparisons,'limitations':['Small sample; validation used for tuning','CIs grouped by paragraph','Exploratory multiple comparisons; intervals are not multiplicity-adjusted','Automatic badcase categories are lexical heuristics, not semantic judgments']}
    if secondary:
        summary['answer_review_secondary']={'scope':policy['scope'],'policy_sha256':saved['answer_review_sha256'],
            'models':{label:{k:v for k,v in report.items() if k!='per_question'} for label,report in secondary.items()},
            'changed_questions':list(policy['changes'])}
    write_json(output/'summary.json',summary)
    safe_csv(output/'model-metrics.csv',[{'model':label,'n':r['n'],'em':r['em'],'em_ci_low':r['em_ci95'][0],'em_ci_high':r['em_ci95'][1],
        'char_f1':r['char_f1'],'char_f1_ci_low':r['char_f1_ci95'][0],'char_f1_ci_high':r['char_f1_ci95'][1],
        'mean_output_characters':r['mean_output_characters'],'stop_count':r['finish_reasons'].get('stop',0),'length_count':r['finish_reasons'].get('length',0)} for label,r in reports.items()])
    safe_csv(output/'predictions-and-errors.csv',details)
    safe_csv(output/'paired-differences.csv',[{k:json.dumps(v) if isinstance(v,list) else v for k,v in r.items()} for r in comparisons])
    return summary


def render(output,plots=True):
    output=Path(output);s=json.loads((output/'summary.json').read_text(encoding='utf-8'))
    if plots:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        labels=list(s['models']);fig,axes=plt.subplots(1,2,figsize=(10,4.2),layout='constrained')
        for ax,key,title in zip(axes,('em','char_f1'),('Normalized exact match','Character F1')):
            vals=[s['models'][label][key] for label in labels];cis=[s['models'][label][key+'_ci95'] for label in labels]
            ax.bar(labels,vals,yerr=[[v-lo for v,(lo,hi) in zip(vals,cis)],[hi-v for v,(lo,hi) in zip(vals,cis)]],capsize=5,color=['#3269a0','#348470','#cb823b','#8663a4','#8b6d46','#4b8798','#af6680'][:len(labels)])
            ax.set(title=title,ylabel='Score (%)',ylim=(0,100));ax.grid(axis='y',alpha=.2)
            if len(labels)>3:ax.tick_params(axis='x',rotation=35,labelsize=8)
        fig.suptitle(f"Actual greedy generation | {s['split']} | n={s['n']} | paragraph bootstrap 95% CI")
        fig.savefig(output/'generation-quality.png',dpi=180)
        fig.savefig(output/'generation-quality.svg')
        p=output/'generation-quality.svg';p.write_text('\n'.join(line.rstrip() for line in p.read_text(encoding='utf-8').splitlines())+'\n',encoding='utf-8',newline='\n');plt.close(fig)
    rows=['| 模型 | EM | 字符 F1 | 正常结束 | 长度上限 |','|---|---:|---:|---:|---:|']
    for label,r in s['models'].items():rows.append(f"| {label} | {r['em']:.2f} | {r['char_f1']:.2f} | {r['finish_reasons'].get('stop',0)} | {r['finish_reasons'].get('length',0)} |")
    text='# Base / SFT / DPO 独立生成评测\n\n'+f"集合：{s['split']}；样本数：{s['n']}。greedy 解码，统一模板和 token 上限。\n\n"+'\n'.join(rows)+'\n\n'
    text+='分数是项目自定义 normalized EM / 字符 F1，不是官方 CMRC 成绩或人工偏好胜率。小样本区间可能很宽；多组探索性比较未做多重校正，不据单次分数宣布稳定提升。\n\n'
    if s.get('answer_review_secondary'):
        text+='辅助口径：对预测生成前声明的 3 道验证题采用 AI 初审答案集合；原始主指标保留。该口径不是人工批准或官方修正，具体逐题分数见 `*-answer-review-scores.json`。\n\n'
        text+='| 模型 | 辅助 EM | 辅助字符 F1 |\n|---|---:|---:|\n'
        for label,r in s['answer_review_secondary']['models'].items():text+=f"| {label} | {r['em']:.2f} | {r['char_f1']:.2f} |\n"
        text+='\n'
    for r in s['comparisons']:
        text+=f"- {r['right']} − {r['left']}：EM {r['em_delta_points']:+.2f} 个百分点，95% CI {r['em_delta_ci95']}；字符 F1 {r['char_f1_delta_points']:+.2f}，95% CI {r['char_f1_delta_ci95']}。\n"
    if plots:text+='\n![真实生成指标与区间](generation-quality.png)\n'
    text+='\n逐题预测与自动错误分类见 `predictions-and-errors.csv`；人工复核笔记建议另存副本，避免重建覆盖。`summary.json` 保留精确值、分组区间与比较方向。\n'
    (output/'REPORT.md').write_text(text,encoding='utf-8',newline='\n')
    document=offline_html(text,output,'独立生成评测')
    (output/'report.html').write_text(document,encoding='utf-8',newline='\n')


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('command',choices=['run','aggregate','report'])
    ap.add_argument('--output',type=Path,required=True);ap.add_argument('--plan',type=Path,default=ROOT/'configs/next_session.json')
    ap.add_argument('--model-root',type=Path,default=ROOT);ap.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    ap.add_argument('--no-plots',action='store_true');ap.add_argument('--reuse-from',type=Path);args=ap.parse_args()
    if args.command=='run':run_suite(json.loads(args.plan.read_text(encoding='utf-8')),args.output,args.model_root,device=args.device,reuse_from=args.reuse_from)
    elif args.command=='aggregate':aggregate(args.output)
    render(args.output,not args.no_plots)
    print('[report] '+str(args.output/'REPORT.md'))


if __name__=='__main__':main()
