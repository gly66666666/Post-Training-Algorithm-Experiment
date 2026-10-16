#!/usr/bin/env python
"""Build one offline report from actual generation, training, segment and resource evidence."""
import argparse
import base64
import csv
from datetime import datetime
import html
import json
from pathlib import Path

from analyze_gpu_pilot import split_history
from data_contracts import require
from eval_suite import safe_csv,offline_html
from training_runtime import write_json


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def build(output,plots=True,evaluation_dir=None):
    output=Path(output)
    evaluation=Path(evaluation_dir) if evaluation_dir else next((p for p in [output/'ablation-validation',output/'validation',output/'final-test'] if (p/'summary.json').is_file()),None)
    require(evaluation is not None,'No complete generation summary available')
    quality=read(evaluation/'summary.json');training=[];segments=[];histories={}
    for folder in sorted((output/'ablations').glob('*')):
        if not (folder/'trainer_state.json').is_file():continue
        state=read(folder/'trainer_state.json');config=read(folder/'run_config.json');manifest=read(folder/'run_manifest.json')
        train,validation=split_history(read(folder/'trainer_log_history.json'))
        require(state['global_step']==state['max_steps'] and [r['step'] for r in train]==list(range(1,state['max_steps']+1)),f'Incomplete training history: {folder.name}')
        calls=[read(p) for p in sorted((folder/'telemetry').glob('*.json'))]
        for call in calls:segments.append({'experiment':folder.name,**call})
        effective=config['effective_training']
        training.append({'experiment':folder.name,'train_pairs':manifest['n_samples'],'optimizer_steps':state['global_step'],
            'learning_rate':effective['learning_rate'],'beta':effective['beta'],
            'framework_last_call_train_loss':read(folder/'train_metrics.json')['train_loss'],
            'unique_logged_step_loss_mean':sum(r['loss'] for r in train)/len(train),
            'trainer_calls':len(calls),'observed_processed_examples_including_replayed_work':sum(c['processed_examples'] for c in calls),
            'data_sha256':manifest['data_sha256']})
        tokens=read(folder/'token_report.json') if (folder/'token_report.json').is_file() else {}
        histories[folder.name]={'train':train,'validation':validation,'validation_pairs':tokens.get('validation',{}).get('rows',0)}
    runs=[read(p) for p in sorted((output/'runs').glob('*/summary.json'))]
    timings=[]
    for run in runs:
        for step in run.get('steps',[]):
            if step.get('finished_utc'):
                timings.append({'run_started_utc':run['started_utc'],'step':step['name'],'status':step['status'],
                    'seconds':(datetime.fromisoformat(step['finished_utc'])-datetime.fromisoformat(step['started_utc'])).total_seconds()})
    result={'scope':'Actual saved outputs; no inference of missing scores. Processed-example totals include any failed/replayed segment work.',
        'generation':quality,'training':training,'segments':segments,'step_timings':timings,
        'candidate_summary':read(output/'candidates/candidate-summary.json') if (output/'candidates/candidate-summary.json').is_file() else None,
        'limits':['Single seed and small validation; no general capability claim','Raw framework train_loss may use restored absolute steps; use unique history mean for descriptive full-run comparison',
            'Step-mean objective is not token-weighted NLL','Device-wide nvidia-smi sampling is not per-process peak VRAM','No billing invoice and no GPU continuous/resumed equivalence control']}
    write_json(output/'session-summary.json',result)
    if training:safe_csv(output/'training-comparison.csv',training)
    if timings:safe_csv(output/'step-timings.csv',timings)
    plot=None
    if plots and histories:
        import matplotlib
        matplotlib.use('Agg');import matplotlib.pyplot as plt
        fig,axes=plt.subplots(2,2,figsize=(11,7.5),layout='constrained')
        for name,history in histories.items():
            train,valid=history['train'],history['validation']
            for ax,key,title in [(axes[0,0],'loss','DPO training objective'),(axes[0,1],'grad_norm','Gradient norm'),(axes[1,0],'learning_rate','Logged learning rate')]:
                ax.plot([r['step'] for r in train],[r[key] for r in train],'.-',label=name);ax.set(title=title,xlabel='Optimizer global step');ax.grid(alpha=.2)
            if valid:axes[1,1].plot([r['step'] for r in valid],[r['eval_rewards/accuracies']*100 for r in valid],'.-',label=name)
        validation_counts=sorted({h['validation_pairs'] for h in histories.values() if h['validation']})
        axes[1,1].set(title='Relative reward ranking | validation n='+str(validation_counts),xlabel='Optimizer global step',ylabel='Accuracy (%)',ylim=(0,100))
        if validation_counts:axes[1,1].axhline(50,color='#888',ls='--')
        axes[1,1].grid(alpha=.2)
        for ax in axes.flat:
            if ax.get_legend_handles_labels()[0]:ax.legend(fontsize=7)
            else:ax.text(.5,.5,'Not recorded',ha='center',va='center',transform=ax.transAxes)
        fig.suptitle('Actual DPO controls: objectives and independent generation answer different questions')
        plot=output/'training-controls.png';fig.savefig(plot,dpi=180);fig.savefig(output/'training-controls.svg');plt.close(fig)
        p=output/'training-controls.svg';p.write_text('\n'.join(r.rstrip() for r in p.read_text(encoding='utf-8').splitlines())+'\n',encoding='utf-8',newline='\n')
    text='# 本次租机会话完整结果\n\n'
    text+=f"生成集合：{quality['split']}；每模型 {quality['n']} 题；已保存 {len(quality['models'])} 个模型的完整预测。\n\n"
    text+='| 模型 | 原始 EM | 原始字符 F1 |\n|---|---:|---:|\n'
    for name,r in quality['models'].items():text+=f"| {name} | {r['em']:.2f} | {r['char_f1']:.2f} |\n"
    text+='\n主指标为自定义 EM/字符 F1；逐题输出、分组置信区间和配对差值见对应评测目录。辅助答案口径单独列在评测报告中，不替换主指标。\n\n'
    quality_plot=evaluation/'generation-quality.png'
    if quality_plot.is_file():text+='![独立生成结果]('+quality_plot.relative_to(output).as_posix()+')\n\n'
    if training:
        text+='## 训练证据\n\n| 实验 | 训练对数 | 更新步数 | 学习率 | 唯一逐步日志均值 |\n|---|---:|---:|---:|---:|\n'
        for r in training:text+=f"| {r['experiment']} | {r['train_pairs']} | {r['optimizer_steps']} | {r['learning_rate']} | {r['unique_logged_step_loss_mean']:.6f} |\n"
        text+='\n日志均值按优化器步计，含四舍五入误差，不是全语料 token 加权 NLL。恢复/重跑的处理行数属于实际进程工作量，可能重复；完整训练轨迹以去重后的 authoritative trainer history 为准。\n'
    if plot:text+='\n![实际训练对照](training-controls.png)\n'
    if result['candidate_summary']:
        c=result['candidate_summary'];text+=f"\n## 下一轮候选\n\n训练问题 {c['prompts']} 个，已生成 {c['candidates']} 个候选；其中 {c['possible_negatives_for_review']} 个满足自动初筛。全部仍待审核，不能作为已经批准的偏好标签。\n"
    text+='\n## 耗时、资源与结论边界\n\n分步耗时见 `step-timings.csv`；GPU 采样见 `runs/*/device-wide-gpu.csv`，进程级 PyTorch 峰值见 runtime/telemetry。环境、下载、加载、训练、生成、导出和备份的口径不同，不混作纯 GPU 训练时间。\n\n本轮属于小样本单种子探索。先检查停止原因、逐题差异、区间和数据标签，再决定复跑种子或扩大数据；不能从训练 loss 或奖励排序单独断言能力提升。最终测试和实际账单以各自明确记录为准。\n'
    (output/'FULL_REPORT.md').write_text(text,encoding='utf-8',newline='\n')
    document=offline_html(text,output,'租机会话完整结果')
    (output/'full_report.html').write_text(document,encoding='utf-8',newline='\n')
    return result


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output-root',type=Path,required=True);ap.add_argument('--no-plots',action='store_true');ap.add_argument('--evaluation-dir',type=Path);a=ap.parse_args()
    build(a.output_root,not a.no_plots,a.evaluation_dir);print('[full-report] '+str(a.output_root/'FULL_REPORT.md'))
