#!/usr/bin/env python
"""Actual reading results by source/script, paired intervals and separate SFT/DPO plots."""
import argparse
import copy
import json
from pathlib import Path

from data_contracts import ROOT, read_jsonl, require
from eval_suite import aggregate, offline_html, safe_csv, scorer
from training_runtime import write_json
from prepare_reading_zh import make_converter


def training_context_note(plan):
    if plan.get('experiment_context')=='eos_repair':
        return ('本轮是 EOS 修复后的延续实验：微型两组和正式 sft-eos 均从旧 SFT merged 独立开始；'
                '新 dpo-eos-1/2 从同一修复 sft-eos merged 开始。old-sft / old-dpo 是历史基线，'
                'old-dpo 并非从本次修复 SFT 训练。不能将此结果当作同预算从 Base 重训的严格消融。'
                '微型32条训练题上的门仅检查过拟合；本表分数来自256题生成验证。'
                '恢复正式 SFT 仍需原模型 ZIP 中的旧 SFT 起点；本次模型 ZIP 不重复包含旧模型。')
    return '每个 DPO 都从本轮同一 SFT merged 起点训练。训练步数对照同时改变热身及余弦日程，不能只归因为多训练了若干步。'


def source_scores(data, predictions, seed=42, bootstrap=2000, convert=None):
    evaluation=scorer(); result={}
    for source in sorted({row['source_name'] for row in data}):
        subset=copy.deepcopy([row for row in data if row['source_name']==source]);ids={r['id'] for r in subset}
        chosen=copy.deepcopy([row for row in predictions if row['id'] in ids])
        if convert:
            for row in subset:row['answers']=[convert(a) for a in row['answers']]
            for row in chosen:row['output']=convert(row['output'])
        result[source]=evaluation.score_report(subset,chosen,seed,bootstrap)
    return result


def script_compliance(data, predictions, convert):
    """Raw predictions remain authoritative; count outputs that the training tw2s policy would change."""
    sources={r['id']:r['source_name'] for r in data};result={}
    for source in sorted(set(sources.values())):
        rows=[r for r in predictions if sources.get(r['id'])==source]
        changed=[r['id'] for r in rows if convert(r['output'])!=r['output']]
        result[source]={'n':len(rows),'non_simplified_outputs':len(changed),'non_simplified_ids':changed,
            'simplified_output_rate_percent':100*(len(rows)-len(changed))/len(rows) if rows else None,
            'criterion':'Raw output equals fixed-point OpenCC tw2s 0.1.7 conversion; empty/incorrect outputs can still satisfy script criterion'}
    return result


def build(output,evaluation,plots=True,bootstrap_override=None):
    output,evaluation=Path(output),Path(evaluation);quality=aggregate(evaluation)
    report=evaluation/'source-report';report.mkdir(parents=True,exist_ok=True)
    plan=json.loads((evaluation/'plan.json').read_text(encoding='utf-8'))
    data=read_jsonl(ROOT/plan['data'],'eval');bootstrap=bootstrap_override or plan['bootstrap']
    convert=make_converter('t2s');script_convert=make_converter()
    by_source={};secondary={};compliance={};table=[];paired=[]
    for model in plan['models']:
        label=model['label'];predictions=read_jsonl(evaluation/(label+'.jsonl'))
        by_source[label]=source_scores(data,predictions,plan['seed'],bootstrap)
        secondary[label]=source_scores(data,predictions,plan['seed'],bootstrap,convert)
        compliance[label]=script_compliance(data,predictions,script_convert)
        for source,record in by_source[label].items():
            table.append({'model':label,'source':source,'n':record['n'],'em':record['em'],'char_f1':record['char_f1'],
                'em_ci95':record['em_ci95'],'char_f1_ci95':record['char_f1_ci95'],
                'non_simplified_outputs':compliance[label][source]['non_simplified_outputs'],
                'simplified_output_rate_percent':compliance[label][source]['simplified_output_rate_percent'],
                'secondary_t2s_em':secondary[label][source]['em'],'secondary_t2s_char_f1':secondary[label][source]['char_f1']})
    for left,right in plan['comparisons']:
        for source in by_source[left]:
            a=by_source[left][source]['per_question'];b=by_source[right][source]['per_question']
            require([r['id'] for r in a]==[r['id'] for r in b],'Source comparison IDs differ')
            differences=[{'group_id':x['group_id'],'em':y['em']-x['em'],'char_f1':y['char_f1']-x['char_f1']} for x,y in zip(a,b)]
            row={'source':source,'left':left,'right':right,'direction':'right_minus_left','n':len(a)}
            for key in ('em','char_f1'):
                row[key+'_delta_points']=sum(r[key] for r in differences)/len(differences)*100
                row[key+'_ci95']=scorer().bootstrap(differences,key,plan['seed'],bootstrap)
            paired.append(row)
    safe_csv(report/'metrics-by-source.csv',table);safe_csv(report/'paired-by-source.csv',paired)
    histories={};training=[]
    for folder in sorted((output/'training').glob('*')):
        if not (folder/'trainer_state.json').is_file():continue
        state=json.loads((folder/'trainer_state.json').read_text(encoding='utf-8'))
        manifest=json.loads((folder/'run_manifest.json').read_text(encoding='utf-8'))
        history=json.loads((folder/'trainer_log_history.json').read_text(encoding='utf-8'))
        train=[r for r in history if 'loss' in r];validation=[r for r in history if 'eval_loss' in r]
        require(len({r['step'] for r in train})==len(train),'Duplicate reading training steps')
        calls=[json.loads(p.read_text(encoding='utf-8')) for p in (folder/'telemetry').glob('*.json')]
        record={'model':folder.name,'stage':manifest['stage'],'rows':manifest['n_samples'],
            'optimizer_steps':state['global_step'],'planned_steps':state['max_steps'],'logged_loss_points':len(train),
            'sparse_logged_loss_mean':sum(r['loss'] for r in train)/len(train) if train else None,
            'processed_examples_including_replayed_work':sum(c['processed_examples'] for c in calls),
            'trainer_call_seconds':sum(c['trainer_call_seconds'] for c in calls),
            'peak_allocated_bytes':max((c.get('pytorch_peak_allocated_bytes',0) for c in calls),default=0),
            'peak_reserved_bytes':max((c.get('pytorch_peak_reserved_bytes',0) for c in calls),default=0),
            'data_sha256':manifest['data_sha256']}
        training.append(record);histories[folder.name]={'stage':manifest['stage'],'train':train,'validation':validation,
            'resume_nodes':sorted({c['restored_start_global_step'] for c in calls if c.get('restored_start_global_step')})}
    if training:safe_csv(report/'training-summary.csv',training)
    result={'scope':'Actual saved reading predictions and training evidence; custom metrics, not official CMRC/DRCD leaderboard scores',
        'starting_weights_context':training_context_note(plan),
        'training_script':'Hans','data_version':plan.get('data_version','synthetic_fixture'),
        'output_script_compliance':compliance,'generation':quality,'by_source':by_source,'secondary_opencc_t2s':secondary,'source_comparisons':paired,'training':training,
        'limits':['Preference labels passed automatic provenance/span/risk checks, not human preference approval',
            'Single seed; paragraph bootstrap does not remove pretraining contamination or all article-level dependence',
            'Secondary OpenCC t2s scoring is declared in advance; primary Simplified-gold/raw-prediction metrics remain unchanged',
            'Sparse logged loss averages are descriptive; not exact full-run or token-weighted loss',
            'No automatic best-checkpoint selection on final test; intervals not adjusted for multiple comparisons']}
    write_json(report/'reading-summary.json',result)
    if plots:
        import matplotlib
        matplotlib.use('Agg');import matplotlib.pyplot as plt
        sources=sorted(next(iter(by_source.values())));labels=list(by_source)
        fig,axes=plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
        for ax,key in zip(axes,('em','char_f1')):
            for i,source in enumerate(sources):
                values=[by_source[label][source][key] for label in labels]
                x=[n+(i-.5)*.36 for n in range(len(labels))]
                intervals=[by_source[label][source][key+'_ci95'] for label in labels]
                errors=[[max(0,v-lo) for v,(lo,hi) in zip(values,intervals)],[max(0,hi-v) for v,(lo,hi) in zip(values,intervals)]]
                ax.bar(x,values,width=.34,label=source,yerr=errors,capsize=3)
            ax.set(xticks=range(len(labels)),xticklabels=labels,ylabel='Score (%)',ylim=(0,100),title=key+' by source')
            ax.tick_params(axis='x',rotation=25);ax.legend();ax.grid(axis='y',alpha=.2)
        fig.suptitle(f"Actual reading generation | {plan['split']} | n={len(data)} | Simplified gold; raw predictions")
        fig.savefig(report/'source-quality.png',dpi=180);fig.savefig(report/'source-quality.svg');plt.close(fig)
        if histories:
            fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
            for name,h in histories.items():
                row=0 if h['stage']=='sft' else 1
                for col,records,key in [(0,h['train'],'loss'),(1,h['validation'],'eval_loss')]:
                    if records:axes[row,col].plot([r['step'] for r in records],[r[key] for r in records],'.-',label=name)
                    for node in h['resume_nodes']:axes[row,col].axvline(node,ls=':',color='#888',alpha=.6)
            for row,stage in enumerate(('SFT','DPO')):
                for col,kind in enumerate(('logged train objective','validation objective')):
                    axes[row,col].set(title=stage+' '+kind,xlabel='Optimizer global step');axes[row,col].grid(alpha=.2)
                    if axes[row,col].get_legend_handles_labels()[0]:axes[row,col].legend()
            fig.savefig(report/'reading-training.png',dpi=180);fig.savefig(report/'reading-training.svg');plt.close(fig)
    text='# CMRC + DRCD 阅读理解实验结果\n\n'
    text+=f"实际生成集合：{plan['split']}；每模型 {len(data)} 题。正式数据的材料、问题、答案与偏好全部已转为简体，CMRC/DRCD 来源分别报告。\n\n"
    text+='| 模型 | 来源 | n | 主 EM | 主字符 F1 | 辅助繁简归一 EM | 辅助字符 F1 |\n|---|---|---:|---:|---:|---:|---:|\n'
    for r in table:text+=f"| {r['model']} | {r['source']} | {r['n']} | {r['em']:.2f} | {r['char_f1']:.2f} | {r['secondary_t2s_em']:.2f} | {r['secondary_t2s_char_f1']:.2f} |\n"
    text+='\n主分数使用冻结简体答案与未经转换的模型预测。OpenCC t2s 仅为预先声明的辅助口径，不覆盖原始预测、不作为官方成绩；另统计仍输出繁体的题数，文字合规不等于回答正确。整体区间见评测目录；分来源区间与配对差值见 CSV/JSON。\n\n'
    text+='| 模型 | 来源 | 输出题数 | 含可转换繁体的输出 | 简体输出比例 |\n|---|---|---:|---:|---:|\n'
    for label, sources in compliance.items():
        for source,r in sources.items():text+=f"| {label} | {source} | {r['n']} | {r['non_simplified_outputs']} | {r['simplified_output_rate_percent']:.2f}% |\n"
    text+='\n'
    if plots:text+='![实际生成分来源结果](source-quality.png)\n\n'
    text+='## 实际训练与恢复\n\n| 模型 | 阶段 | 数据条/对数 | 完成步数 | 计划步数 | Trainer 累计秒 |\n|---|---|---:|---:|---:|---:|\n'
    for r in training:text+=f"| {r['model']} | {r['stage']} | {r['rows']} | {r['optimizer_steps']} | {r['planned_steps']} | {r['trainer_call_seconds']:.2f} |\n"
    if plots and histories:text+='\n![SFT 与 DPO 分别展示](reading-training.png)\n'
    text+='\n## 数据、资源及限制\n\nSFT 3072 条（CMRC 1024、DRCD 2048），偏好 1536 对（CMRC 512、DRCD 1024）。chosen 来自原人工 QA，负例经来源/跨度/别名/长度/问法等自动风险审核；没有逐条人工偏好批准。原始 CMRC 小集及其最终测试材料未混入本版本。\n\n'
    text+=training_context_note(plan)+'单种子和多组比较用于探索，不承诺提升。训练、环境、下载、生成、导出和备份计时分开查看。GPU 采样在会话根目录 runs/*/device-wide-gpu.csv，进程峰值在 telemetry；费用以平台账单为准。\n\n'
    text+='结果轻量 ZIP 用于分析；模型 ZIP 用于恢复，包含必要 SFT 起点和优化器状态。确认离实例备份可读后再到平台关机，脚本不会自动关机。\n'
    if plan['split']=='synthetic_cpu_smoke':text='> 本文件来自微型随机 CPU 模型及合成测试数据，仅验收报告工程；下方正式数据方案不是本次微型测试的训练规模。\n\n'+text
    (report/'READING_REPORT.md').write_text(text,encoding='utf-8',newline='\n')
    (report/'reading_report.html').write_text(offline_html(text,report,'CMRC + DRCD 实验报告'),encoding='utf-8',newline='\n')
    return result


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output-root',type=Path,required=True)
    ap.add_argument('--evaluation',type=Path,required=True);ap.add_argument('--no-plots',action='store_true');a=ap.parse_args()
    build(a.output_root,a.evaluation,not a.no_plots)
