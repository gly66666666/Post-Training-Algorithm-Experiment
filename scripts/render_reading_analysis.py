#!/usr/bin/env python3
"""Render audited reading-run statistics into a Chinese report and offline figures."""
import argparse
import base64
from collections import Counter
import csv
import html
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]
EXPERIMENT='2026-10-17-reading-hans-run'
COLORS=['#64748b','#15803d','#2563eb','#d97706','#9333ea']
NAMES=['Base','SFT','DPO','DPO lr=1e-5','DPO 768步']


def table(header,rows):
    def cell(value):return html.escape(str(value)).replace('|','\\|').replace('\n',' ')
    return '\n'.join(['| '+' | '.join(header)+' |','| '+' | '.join(['---']*len(header))+' |']+
        ['| '+' | '.join(cell(v) for v in row)+' |' for row in rows])


def render_report(s,curves,questions,data,gpu):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    import numpy as np
    fonts={f.name for f in font_manager.fontManager.ttflist}
    font=next((f for f in ['Microsoft YaHei','Noto Sans CJK SC','SimHei','WenQuanYi Zen Hei'] if f in fonts),None)
    if font is None:raise ValueError('A Chinese font is required; install Microsoft YaHei or Noto Sans CJK SC')
    plt.rcParams.update({'font.family':font,'axes.unicode_minus':False,'figure.dpi':125,'savefig.dpi':170,
        'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.18,
        'font.size':10,'svg.hashsalt':EXPERIMENT,'svg.fonttype':'path'})
    figures=ROOT/'figures'/EXPERIMENT;figures.mkdir(parents=True,exist_ok=True)
    report=ROOT/'experiments'/EXPERIMENT;report.mkdir(parents=True,exist_ok=True)
    results=ROOT/'results'/EXPERIMENT
    def save(fig,name):
        fig.savefig(figures/(name+'.png'),bbox_inches='tight',facecolor='white')
        path=figures/(name+'.svg');fig.savefig(path,bbox_inches='tight',metadata={'Date':None})
        path.write_text('\n'.join(line.rstrip() for line in path.read_text(encoding='utf-8').splitlines())+'\n',encoding='utf-8',newline='\n')
        plt.close(fig)
    def picture(name,caption):return f'\n![{caption}](../../figures/{EXPERIMENT}/{name}.png)\n\n{caption}\n'
    labels=list(s['scores']);scores=list(s['scores'].values());x=np.arange(5)
    fig,(ax,bx)=plt.subplots(1,2,figsize=(12,4.4),layout='constrained')
    f1=[r['char_f1'] for r in scores];ci=np.array([r['char_f1_ci95'] for r in scores]).T
    ax.bar(x,f1,color=COLORS,width=.65);ax.errorbar(x,f1,yerr=[np.array(f1)-ci[0],ci[1]-np.array(f1)],fmt='none',ecolor='#1e293b',capsize=4)
    ax.set(xticks=x,xticklabels=NAMES,ylabel='字符 F1（0–100）',ylim=(0,9),title='独立生成验证：n=256 / 模型；分材料 bootstrap 95% CI')
    ax.tick_params(axis='x',rotation=15)
    for i,v in enumerate(f1):ax.text(i,v+.8,f'{v:.2f}',ha='center')
    pairs=s['comparisons'];ys=np.arange(len(pairs));delta=[r['char_f1_delta_points'] for r in pairs];cis=np.array([r['char_f1_ci95'] for r in pairs]).T
    bx.errorbar(delta,ys,xerr=[np.array(delta)-cis[0],cis[1]-np.array(delta)],fmt='o',color='#1d4ed8',capsize=4)
    bx.axvline(0,color='#64748b',ls='--');bx.set(yticks=ys,yticklabels=[f"{r['right']} − {r['left']}" for r in pairs],xlabel='字符 F1 差值（百分点）',title='配对差值；单种子、探索性区间，未校正多重比较');bx.invert_yaxis()
    fig.suptitle('所有模型 EM=0；1280/1280 条输出用满 64 tokens，生成质量未通过验收',fontsize=14)
    save(fig,'01-quality')
    fig,ax=plt.subplots(figsize=(10,4.3),layout='constrained')
    for i,source in enumerate(['cmrc2018','drcd']):
        r=[v for v in s['by_source'] if v['source']==source];values=[v['char_f1'] for v in r];c=np.array([v['char_f1_ci95'] for v in r]).T
        ax.bar(x+(i-.5)*.34,values,width=.32,label=source.upper()+'，n=128',yerr=[np.array(values)-c[0],c[1]-np.array(values)],capsize=3)
    ax.set(xticks=x,xticklabels=NAMES,ylabel='字符 F1（0–100）',title='来源分开统计；区间为材料分组 bootstrap 95% CI');ax.legend();save(fig,'02-sources')
    fig,axes=plt.subplots(1,3,figsize=(13,4.1),layout='constrained');ds=s['diagnostics']
    metrics=[('reference_prefix_ge2_count',256/100,'参考答案前缀比例（%）\n使用标准答案，仅作诊断'),('mean_repeated_trigram_fraction',.01,'平均重复字符三元组比例（%）'),('mean_han_fraction_nonspace',.01,'非空白字符中的汉字比例（%）')]
    for ax,(key,div,title) in zip(axes,metrics):
        v=[d[key]/div for d in ds];ax.bar(x,v,color=COLORS);ax.set(xticks=x,xticklabels=NAMES,ylim=(0,105),title=title);ax.tick_params(axis='x',rotation=35)
        for i,n in enumerate(v):ax.text(i,n+2,f'{n:.1f}',ha='center',fontsize=9)
    save(fig,'03-diagnostics')
    fig,axes=plt.subplots(2,2,figsize=(12,7),layout='constrained')
    for idx,name in enumerate(labels[1:]):
        ax=axes.flat[idx];rs=[r for r in curves if r['model']==name];tr=[r for r in rs if 'loss' in r];ev=[r for r in rs if 'eval_loss' in r]
        ax.plot([r['step'] for r in tr],[r['loss'] for r in tr],color=COLORS[idx+1],label='训练（日志窗口）')
        ax.plot([r['step'] for r in ev],[r['eval_loss'] for r in ev],'o-',color='#dc2626',label='验证（教师强制）')
        if name in ('sft','dpo'):ax.axvline(2,color='#111827',ls=':',label='第2步保存后恢复')
        ax.set(xlabel='全局优化器步数',ylabel='SFT CE loss' if name=='sft' else 'DPO sigmoid loss',title=name+'（不同目标不直接比较数值）');ax.legend(fontsize=8)
    save(fig,'04-training-loss')
    fig,axes=plt.subplots(2,2,figsize=(12,7),layout='constrained')
    for idx,name in enumerate(labels[1:]):
        rows=[r for r in curves if r['model']==name and 'loss' in r]
        axes[0,0].plot([r['step'] for r in rows],[r.get('grad_norm',float('nan')) for r in rows],color=COLORS[idx+1],label=name)
        axes[0,1].plot([r['step'] for r in rows],[r['learning_rate'] for r in rows],color=COLORS[idx+1],label=name)
        if name=='sft':continue
        ev=[r for r in curves if r['model']==name and 'eval_loss' in r]
        axes[1,0].plot([r['step'] for r in ev],[r['eval_rewards/accuracies']*100 for r in ev],'o-',color=COLORS[idx+1],label=name)
        axes[1,1].plot([r['step'] for r in ev],[r['eval_rewards/margins'] for r in ev],'o-',color=COLORS[idx+1],label=name)
    for ax,title,y in zip(axes.flat,['梯度范数（SFT 有早期尖峰）','实际学习率：768步组调度也改变','DPO 教师强制排序准确率（n=128）','DPO 奖励差距：不能当作生成质量'],['L2 norm','learning rate','准确率（%）','reward margin']):
        ax.set(xlabel='全局优化器步数',ylabel=y,title=title);ax.legend(fontsize=8)
        ax.axvline(2,color='#64748b',ls=':',alpha=.5)
    save(fig,'05-optimization')
    fig,(ax,bx)=plt.subplots(1,2,figsize=(12,4.3),layout='constrained')
    phases=s['phase_seconds'];phase_names=['setup_and_preflight','training_entries','training_checks','generation','report'];phase_labels=['安装与预检','训练入口含加载/导出','训练产物检查','五模型生成','服务端汇总']
    ax.barh(phase_labels,[phases[k]/60 for k in phase_names],color=['#94a3b8','#2563eb','#7c3aed','#0891b2','#16a34a']);ax.invert_yaxis();ax.set(xlabel='分钟',title='成功流水线分段（总110.66分钟；不含备份/空闲）')
    t=s['training'];xx=np.arange(4);a=[r['framework_runtime_seconds']/60 for r in t];b=[r['trainer_internal_preparation_residual_seconds']/60 for r in t]
    bx.bar(xx,a,label='Trainer 内部计时');bx.bar(xx,b,bottom=a,label='外围准备/参考 log-prob 等')
    bx.set(xticks=xx,xticklabels=NAMES[1:],ylabel='分钟',title='同一 Trainer 调用的计时口径');bx.tick_params(axis='x',rotation=20);bx.legend(fontsize=8);save(fig,'06-runtime')
    fig,axes=plt.subplots(2,1,figsize=(12,6),sharex=True,layout='constrained')
    times=[r['elapsed_minutes'] for r in gpu];axes[0].plot(times,[r['used_gib'] for r in gpu],lw=.8,color='#1d4ed8');axes[0].axhline(24,color='#dc2626',ls='--',label='设备标称24 GiB');axes[0].set(ylabel='设备显存（GiB）',ylim=(0,25),title='RTX 3090 设备级采样：2857点，约2秒间隔；非 PyTorch allocated');axes[0].legend()
    axes[1].plot(times,[r['utilization_percent'] for r in gpu],lw=.6,color='#15803d');axes[1].set(ylabel='GPU 利用率（%）',xlabel='自流水线开始经过的分钟（初始安装阶段未采样）',ylim=(0,105))
    for ax in axes:
        for name in ['sft-stop-at-2','dpo-stop-at-2','dpo-lr1e5-train','dpo-steps768-train','fair-generation-suite']:
            step=next((r for r in s['steps'] if r['step']==name),None)
            if step:
                from datetime import datetime
                minute=(datetime.fromisoformat(step['started_utc'])-datetime.fromisoformat(s['started_utc'])).total_seconds()/60
                ax.axvline(minute,color='#64748b',ls=':',alpha=.5)
    save(fig,'07-gpu')
    fig,(ax,bx)=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    splits=['sft_train','pref_train','sft_validation','pref_validation','eval_validation','eval_test'];xx=np.arange(6)
    a=[s['data'][k]['by_source']['cmrc2018'] for k in splits];b=[s['data'][k]['by_source']['drcd'] for k in splits]
    ax.bar(xx,a,label='CMRC2018');ax.bar(xx,b,bottom=a,label='DRCD→简体');ax.set(xticks=xx,xticklabels=['SFT训练','偏好训练','SFT验证','偏好验证','生成验证','最终测试\n未运行'],ylabel='条 / 对',title='冻结数据：六集合材料全局隔离');ax.legend()
    for i,n in enumerate(a):ax.text(i,n+b[i]+35,str(n+b[i]),ha='center')
    answers=[len(row['messages'][-1]['content']) for row in data['sft_train']]
    bx.hist(answers,bins=np.arange(0,max(answers)+2),color='#15803d');bx.set(xlabel='SFT 示范答案字符数',ylabel='样本数',title='3072条短答案：监督 token 占非padding输入约1.19%')
    save(fig,'08-data')
    sections=[]
    def add(text):sections.append(text.strip())
    add('''# 全简体中文阅读理解 SFT → DPO：真实 RTX 3090 实验报告

实验日期：2026-10-17。运行标识：`20261017-102118-cf7c00`。本报告以下载后完整校验的真实轻量备份为证据，使用现有评分器重新计算分数和区间；不运行新训练，也不补造缺失指标。

**结论：工程流程跑通，生成质量验收失败。** SFT 学到了大量参考答案前缀，但没有正常结束；三组 DPO 的排序指标很高，自由生成却没有改善。现在应先定位结束/重复故障，再开展算法收益实验。最终512题保持冻结，未运行。

[离线 HTML（下载后直接打开）](report.html) · [机器汇总](../../results/2026-10-17-reading-hans-run/summary.json) · [逐题结果](../../results/2026-10-17-reading-hans-run/per-question.csv) · [复核清单](../../results/2026-10-17-reading-hans-run/verification.json)

## 1. 背景、意义与本轮问题

预训练 Base 模型擅长续写，不天然保证遵循“只给最短答案”的聊天协议。SFT 用人工问答示范建立任务与结束行为；DPO 用 chosen/rejected 的相对概率优化偏好。后者的教师强制排序目标不等于自由生成正确率，必须用同题、同模板、同解码和独立材料验证。

本轮从旧的128条/64对工程小样本扩至3072条 SFT 和1536对规则偏好，加入已转简体的 DRCD。研究三个问题：SFT 是否改善阅读生成；同一起点的 DPO 是否带来额外收益；提高 DPO 学习率或训练步数是否有利。实验的价值也包括暴露“训练指标通过，但回答不可用”的失败条件，避免把脚本退出成功当作模型成功。

## 2. 证据、完整性与可验证边界''')
    model_boundary='已独立核对完整模型ZIP的全部CRC/成员SHA及评测权重身份，四组最终adapter与对应checkpoint一致；详见汇总中的model_verification。未执行新的模型推理。' if 'model_verification' in s else '当前轻量包提供配置和服务器导出检查日志，尚不能在本机独立复算每个完整权重文件。模型下载完成并通过完整验证后，定时任务会补充权重与checkpoint证据。'
    if 'model_verification' not in s and s.get('model_download_check',{}).get('status')=='integrity_failed':
        failure=s['model_download_check']
        model_boundary=('**本地模型包完整性校验失败，不能当作可恢复备份。** '+
            '在两次间隔至少60秒的稳定观测、目录可读并成功取得Windows拒绝写共享的只读句柄后，读取成员触发：`'+failure['reason']+'`。'+
            '这是本次检查遇到的首个失败成员，不意味着其他成员已全部通过；没有继续完整权重头检查或新的模型推理。'+
            '可能是下载未完成/暂停或文件损坏，现有证据不能区分，不能直接认定云端源文件损坏。'+
            '原下载未改名、删除或覆盖；请检查下载器状态并恢复下载，必要时将重新下载另存新副本。云端模型先保留。'+
            '[失败检查记录](../../results/'+EXPERIMENT+'/model-download-check.json)。监控继续每20分钟观察；相同文件签名不重复全量扫描，文件变化后重新校验。')
    add(f'''结果 ZIP：`reading-results-20261017-102118-cf7c00.zip`，{s['archive_bytes']:,}字节，287个成员。中央目录、全部 CRC、清单成员/大小和逐成员 SHA256 均通过；导入231个小型证据文件并再次核对摘要。原件未改名或覆盖，大型 tokenizer/权重没有为本报告全部解压。ZIP 的计算 SHA256：

`{s['results_archive']['archive_sha256']}`

未取得独立下载的服务端 `.sha256` 文件，因此不声称已与该外部文件比较。内部清单校验可发现下载损坏，不等于独立来源的签名认证。训练 canonical JSON 行摘要与 JSONL 文件字节 SHA 是不同口径，分别核对，不能直接互比。

源码包记录提交：`{s['source_bundle_commit']}`；固定数据清单 SHA：`{s['data_manifest_sha256']}`。服务端从源码包运行，不能凭本机 Git HEAD 推定云端另有 Git checkout。

**完整模型备份：{s['model_archive_status']}。** {model_boundary}安全张量头检查也不能替代真实推理或 GPU 连续/恢复等价性。''')
    if 'model_verification' in s:
        model=s['model_verification']
        add('### 2026-10-18完整模型备份补充验收\n\n'+
            f"正式ZIP包含{model['archive_members']}个成员、{model['archive_bytes']:,}字节，已通过完整CRC和逐成员SHA256，校验UTC时间为{model['verified_utc']}。模型ZIP的SHA256：\n\n`{model['archive_sha256']}`\n\n"+
            '[完整模型验收JSON](../../results/'+EXPERIMENT+'/model-verification.json)。四组merged的实际文件摘要均匹配生成评测记录，数据清单与冻结版本一致；每组merged、adapter、最终checkpoint三处tokenizer.json均匹配实际评测tokenizer。未找到可独立比对的服务端外部SHA文件，不把内部清单当外部签名。\n\n'+
            table(['模型','merged参数元素 / dtype','LoRA参数元素 / dtype','merged GiB / 分片','最终checkpoint','adapter一致 / 恢复文件'],
                [[name,f"{m['merged']['parameter_elements']:,} / BF16",f"{m['adapter']['parameter_elements']:,} / F32",f"{m['merged']['file_bytes']/2**30:.3f} / {m['merged_weight_shards']}",m['checkpoint_global_step'],str(m['final_adapter_equals_checkpoint'])+' / '+str(m['optimizer_scheduler_rng_files_present'])] for name,m in model['models'].items()])+
            '\n\n每组merged保存338个张量，LoRA保存392个张量；r=16的矩阵维度与七类目标层一致，各类56个LoRA张量。模型28层、hidden=1536、中间维度8960、12个注意力头/2个KV头、词表151936，embedding与输出头声明共享。参数元素按安全张量存储计数，共享权重不重复计入；LoRA元素约为基座的1.20%。EOS=151645、PAD=151643均与轻量结果契约一致。\n\noptimizer.pt、scheduler.pt、rng_state.pth的字节完整性与清单SHA已随全包校验，最终checkpoint步数分别384/384/384/768。这里只检查文件和配置，不反序列化pickle、不执行恢复或adapter/merged推理等价性对照；权重值的有限性与新生成质量没有新增验证。\n\n历史事件：10月17日23:19尚为临时文件时，DPO checkpoint-384的optimizer.pt发生CRC失败。10月18日正式ZIP在文件状态变化后全量重验通过，说明现在的副本已通过这一项完整性验收；旧失败记录保留为历史，不能据它继续断言当前文件损坏，也不能据它推定当时云端源文件有问题。')
    add('## 3. 数据构成、简体转换和许可\n\n'+table(['集合','CMRC2018','DRCD→简体','总计'],[[k,s['data'][k]['by_source']['cmrc2018'],s['data'][k]['by_source']['drcd'],s['data'][k]['n']] for k in splits]))
    add('''数据版本 `reading_zh_hans_v2`。训练来自官方 train，生成验证与最终测试来自各自独立材料；六集合以简体材料归一化摘要全局隔离，全部官方 dev/test 材料及旧 mini 的296段均不进入训练。段落去重不能排除所有语义近重复、文章相关性或预训练污染。CMRC 最终测试使用公开 dev 子集，不能称官方隐藏测试成绩。

CMRC2018 固定提交 `c0eb1b6ba219847457e6af3180da722bbeb656af`，许可 CC BY-SA 4.0；DRCD 固定提交 `b944790de5af02c5fbb7cd9cb1473d27d169eebf`，许可 CC BY-SA 3.0。原作者、来源、许可与题号见[数据卡](../../data/reading_zh_hans_v2/README.md)；本报告逐题 CSV 中的题目/短答案与引用输出延续各自来源的归因和相同方式共享义务，模型输出并不改变原始材料许可。

所有模型可见的材料、问题、别名答案和偏好两侧均使用固定 `opencc-python-reimplemented==0.1.7`、`tw2s` 重复转换到稳定，并证明转换前后的答案跨度，不用单字黑名单删除专名。原始来源 ID、偏移摘要与 `source_script` 保留；简体训练不意味着模型输出必然全简体。

1536对训练和128对验证偏好都是自动风险审核后的 `rule_constructed`，rejected 是同材料另一题的答案；**不是逐对人工批准的偏好**。别名、跨度、相似问题与长度过滤不能保证所有负例必错。chosen/rejected 平均字符数5.197/5.294，平均 token 数3.918/4.061，未见很大的总体长度差，但仍可能存在容易利用的语义/格式捷径。''')
    add(picture('08-data','数据来源与短答案长度；集合规模不是独立人工偏好审核规模。'))
    add('## 4. 实际环境、模型和训练参数')
    add(table(['项目','实际记录'],[['GPU','RTX 3090；标称24576 MiB；预检可用23.56 GiB；不是前轮4090'],['驱动 / CUDA',s['driver']+' / '+s['environment']['cuda_runtime']],['Python',s['environment']['python']],['训练库','；'.join(k+' '+v for k,v in s['environment']['versions'].items())],['Base',s['model']],['模型固定提交',s['model_revision']],['数值与注意力','BF16；SDPA；gradient checkpointing；BF16 backward预检通过'],['LoRA','r=16，alpha=32，dropout=0.05；q/k/v/o、gate/up/down 七类线性层'],['模板','qwen_chat.jinja；EOS=<|im_end|> / 151645，PAD=<|endoftext|> / 151643']]))
    add('CPU快照的 logical count 是进程可见值，不等于平台承诺的独占分配。LoRA 配置未声明训练 embedding/lm_head；冻结这些层是否影响结束行为仍需对照，不可凭配置直接判定根因。')
    add(table(['阶段','训练条/对','有效batch','lr','优化器步','实际处理条/对','恢复'],[[r['model'],r['rows'],r['effective_batch'],f"{r['learning_rate']:g}",r['optimizer_steps'],r['processed_examples'],'2→'+str(r['optimizer_steps']) if r['resume_nodes'] else '无中途试停'] for r in s['training']]))
    add('''SFT有效 batch=2×4，cosine、warmup_ratio=.03；DPO=1×4，beta=.1，sigmoid loss，warmup_ratio=.1。均为单种子42、max_length=1536、eval每96步、log每8步。三组 DPO 都从同一个新 SFT merged 初始化并使用相同冻结 SFT 参考策略。768步组虽然配置 epoch字段仍为1，但 max_steps覆盖后实际到2轮；其 warmup 和 cosine轨迹也变化，不能称只改变训练次数的纯对照。

SFT预检3072条均检查 assistant mask、角色边界与 EOS，最大682tokens，无截断；验证最大648。真实 collator另抽2条、9个受监督token检查通过，不能当作全训练每一批的标签审计。DPO训练最大655、验证最大657tokens，额外EOS=0、截断=0。

实际 SFT 非padding输入1,126,195 tokens，监督13,409 tokens（约1.19%，每条约4.36个监督token，含结束/模板位置的实际统计）。长材料、短答案会降低监督密度并增加每个有效标签的算力开销，但 assistant-only mask 本身是设计，不是看到比例低就应解除材料掩码。''')
    add('## 5. 公平独立生成结果：质量门未通过\n\n'+table(['模型','EM','字符F1','F1 95% CI','到达长度上限'],[[name,'0',f"{r['char_f1']:.4f}",f"[{r['char_f1_ci95'][0]:.4f}, {r['char_f1_ci95'][1]:.4f}]",'256/256'] for name,r in s['scores'].items()]))
    add('''五模型共享256题（CMRC/DRCD各128）、模板、seed=42、greedy、max_input_tokens=1536、max_new_tokens=64；输入token数逐题一致。所有1280条输出都是64token，未观测到按配置EOS结束。评分将整段输出与参考答案比较，追加的重复文字会使 EM=0，并降低字符F1；64token是截断护栏，扩大到128/256并不能凭空修好停止。

主分数使用未经文字转换的输出与冻结简体答案；本轮辅助t2s分数未改变主结果。项目的归一化与字符F1不等于官方 CMRC 指标，不能作为官方榜单分数。以材料为分组、2000次bootstrap，模型差值用配对重采样；单种子且多组探索性比较，没有校正多重比较。全零EM的bootstrap区间[0,0]退化，0/256的二项Wilson95%区间约[0,1.48%]，不意味着总体真实EM精确等于零。''')
    add(picture('01-quality','独立生成字符F1及配对差值。SFT相对Base提高约2.12点，但DPO相对SFT下降约1.32点。'))
    add(table(['差值（右−左）','F1百分点','配对95% CI'],[[r['right']+' − '+r['left'],f"{r['char_f1_delta_points']:+.4f}",f"[{r['char_f1_ci95'][0]:+.4f}, {r['char_f1_ci95'][1]:+.4f}]" ] for r in s['comparisons']]))
    add(table(['模型','CMRC F1（n=128）','DRCD F1（n=128）'],[[name]+[f"{next(r['char_f1'] for r in s['by_source'] if r['model']==name and r['source']==source):.4f}" for source in ['cmrc2018','drcd']] for name in labels]))
    add(picture('02-sources','CMRC与DRCD分开验证，不能将不同来源分数差异直接归因于简繁转换。'))
    add('## 6. 为什么答案看似答对，EM仍是0？\n\n'+table(['模型','参考答案开头（/256）','重复三元组均值','汉字比例均值','仍可转简体输出'],[[r['model'],r['reference_prefix_ge2_count'],f"{r['mean_repeated_trigram_fraction']:.1%}",f"{r['mean_han_fraction_nonspace']:.1%}",r['non_simplified_outputs']] for r in ds]))
    add('''**已证实的直接失败链条：** 模型输出答案片段 → 未在正确位置结束 → 继续重复/混杂字符 → 到64token强制截断 → 完整输出不等于答案，EM全部为0。SFT的227/256条输出以至少2个归一化字符的某个参考别名开头，说明它学到了大量答案前缀，不能简化成“完全没学会中文阅读”。这一诊断使用了标准答案；短别名、部分答案和边界错误仍可能出现，**不能将88.67%包装成准确率**，也不能在线依赖标准答案裁剪。

Base有248/256条照抄指令前缀，提示预训练续写模型尚未适应当前聊天输出协议。SFT后照抄消失，但高重复和低汉字比例出现；三组DPO都未恢复正常停止。DPO最终排序准确率均127/128（99.22%，Wilson95%约95.71%～99.86%），但这只是在给定正确/错误短答案下比较概率。离线偏好对没有直接覆盖“正确答案后追加垃圾、重复、不结束”等真实生成坏例，不能期待高排序分自动修复这些行为。

**最应排查但尚未确诊的因素：**

1. EOS的实际学习与推理识别：检查模型在参考答案结束位置对151645/151643等结束符的概率和排名，保存原始生成token ID。现有生成程序显式传EOS/PAD，模板/mask预检包含EOS，因此不能直接宣布“忘了设置EOS”。日志没有原始生成ID/分布，尚不能分清未产生目标EOS、其他结束符或其他生成因素。
2. Base到聊天格式的适应与短监督：SFT只训练一轮、答案很短，LoRA只调线性层，可能学会答案而未稳定建立结束行为；这些是待验证假设。需要8～32条过拟合与小规模标准Instruct起点对照。不能把少样本、短监督或冻结embedding任意一项说成唯一原因。
3. adapter合并、tokenizer与数值路径：现有导出结构检查通过，仍需用同一小批prompt比较Base+adapter和merged，核对原始EOS和首个分歧token；BF16/SDPA与另一小规模数值路径对照只在出现差异后展开。模型包未完整时，本机不能假装做过该验证。
4. DPO目标与数据失配：规则负例过于简单、分布外生成失控、训练强度等都可能加重退化。本轮增大学习率/步数没有生成收益，不能据此推断所有DPO无效或唯一是过拟合。

**目前不支持的解释：** 没有OOM/输入被截断的证据；繁体并非全局EM=0的主要解释（SFT原始输出0条仍可转简体）；单纯把64上限加大不是修复；训练loss下降不能证明回答质量好。''')
    if 'reference_token_lengths' in s:
        audit=s['reference_token_lengths'];add('### 用实际tokenizer核算64-token预算\n\n'+table(['集合','条数','答案别名数','最长答案token','最长答案含EOS','全部可放入64'],[[k,v['rows'],v['answer_aliases'],v['max_answer_tokens'],v['max_answer_plus_eos_tokens'],v['all_reference_aliases_fit_64_including_eos']] for k,v in audit['splits'].items()])+'\n\n核算使用本次真实导出的tokenizer，验证其文件SHA；没有加载语言模型。256道生成验证题的297个参考别名最长16token，加EOS是17；训练答案最长含EOS34token。**64token足以容纳所有参考答案及结束符，因此全体失败不能归因于标准答案放不下。** 这不保证模型的任意绕行输出都能在64内完成；应修复最短答案和结束行为，而非把绕行当正常要求。详见[长度核算JSON](../../results/'+EXPERIMENT+'/reference-token-lengths.json)。')
    add(picture('03-diagnostics','重复统计基于归一化字符三元组；参考答案前缀是用金标准作诊断，不是新评测指标。'))
    example_id=next(r['id'] for r in questions if r['model']=='sft')
    ex=[r for r in questions if r['id']==example_id]
    add('### 同题真实输出片段\n\n问题：'+ex[0]['question']+'\n\n参考答案：'+json.dumps(ex[0]['gold_answers'],ensure_ascii=False)+'\n\n'+table(['模型','输出开头（前140字符；省略部分不参与重新评分）'],[[r['model'],r['output'][:140]+('…' if len(r['output'])>140 else '')] for r in ex]))
    add('完整原始输出与逐题分数保存在CSV；不通过事后裁剪替换本轮主分数。')
    add('## 7. 训练、恢复与导出：工程证据和质量证据分开\n\n'+table(['模型','首→末日志训练loss','首→末验证loss','全运行返回loss/步','最终框架train_loss'],[[r['model'],f"{r['first_logged_train_loss']:.4f} → {r['last_logged_train_loss']:.4f}",f"{r['first_eval_loss']:.4f} → {r['last_eval_loss']:.4f}",f"{r['full_returned_loss_per_update']:.6f}",f"{r['final_framework_reported_train_loss']:.6f}"] for r in s['training']]))
    add('''从每次调用的实际执行步数和处理样本求和：SFT/DPO各为2步试停+382步恢复，两组对照384/768步。最终trainer_state、history、实际token报告和数据canonical摘要相互一致；重叠日志按“类型+全局step”去重，本轮最终history没有冲突重复。恢复运行的最终框架train_loss包含特定分母/统计窗口，不能替代完整运行。这里“全运行返回loss/步”是各调用 returned_training_step_loss_sum / 实际总步数，既不同于稀疏日志均值，也不是重新按每个监督token加权的损失。

SFT验证loss在第288步约2.5064，第384步2.5077，已趋平；不能只据这个很小变化断言严重过拟合。早期梯度在第16步约138.13，需结合grad clipping及数值有限性观察，后续没有由此证明训练崩溃。SFT与DPO是不同目标，不能按loss大小评判哪种“更好”。

两个主阶段有第2步checkpoint恢复证据，四组最终导出检查都通过；这是恢复可执行与结构验收，**不是本次GPU连续训练/恢复训练权重完全相等的实验**。此前tiny CPU零差异对照也不能替代该实验。

主DPO最终 chosen reward约+0.1073、rejected约−3.6295，margin约3.7368；更强对照的margin约6.66/6.97，chosen改善仍小，主要是压低rejected相对概率。这解释了为何排序目标能很好而生成差，但没有证明唯一因果机制。''')
    add(picture('04-training-loss','SFT与DPO独立坐标展示；黑色竖线标出主阶段第2步保存/恢复位置。'))
    add(picture('05-optimization','学习率、梯度及排序指标。DPO更大margin并未转化成干净生成。'))
    add('## 8. 时间、显存、吞吐和费用口径\n\n'+table(['阶段','优化步/秒（Trainer内部）','Trainer内部秒','外层调用秒','峰值allocated GiB','峰值reserved GiB'],[[r['model'],f"{r['optimizer_steps']/r['framework_runtime_seconds']:.3f}",f"{r['framework_runtime_seconds']:.2f}",f"{r['trainer_outer_call_seconds']:.2f}",f"{r['peak_allocated_gib']:.2f}",f"{r['peak_reserved_gib']:.2f}"] for r in s['training']]))
    add(f'''已知训练+评测流水线为110分39.55秒（北京时间18:21:18至20:11:57），不含后续备份、上传、停机前空闲或平台启动时间。安装和预检689秒，其中PyTorch安装约553秒；训练入口3999秒（包括模型加载/导出/参考准备）、额外产物检查38秒、五模型生成1900秒、服务端汇总12秒，其余为进程切换等未归段开销。

DPO主阶段框架累计约487.96秒，但外层Trainer调用1149.67秒；差额约661.71秒主要对应两次参考log-prob预计算及相关准备，不能把恢复段/框架计时当完整阶段耗时。三组DPO涉及4次新进程，训练集参考预计算每次约5分28秒，总约22分钟。后续可按严格指纹缓存参考log-prob，需同时键入参考权重、数据、模板、tokenizer、数值精度和截断契约，不能混用策略或旧数据。

CUDA allocated峰值是活跃张量，reserved包含缓存，设备采样又包含上下文等开销，三者不能混为一谈。设备级显存采样最高{s['gpu_statistics']['peak_device_used_gib']:.2f}GiB；2857点利用率简单均值{s['gpu_statistics']['mean_sampled_utilization_percent']:.2f}%，仅覆盖训练和评测，不含初始安装，约2秒采样也可能错过瞬时峰值。五模型逐题生成各约6.3分钟，后续在修复正确性后再评估批量生成吞吐。

没有本轮实际单价/账单。已知时长费用下界公式：**每小时单价P × {s['known_run_seconds_before_backup']/3600:.4f}小时**，另加备份和空闲等；旧4090报价不适用本次3090。''')
    add(picture('06-runtime','分阶段耗时与训练计时口径；避免把参考预处理遗漏为“训练只用了几分钟”。'))
    add(picture('07-gpu','设备级显存与利用率时间序列；横轴从流水线开始计算，初始安装阶段没有采样。'))
    add('''## 9. 下一轮实验：先通过质量门，再集中上云完成对照

| 优先级 | 工作与控制变量 | 通过标准 / 产物 |
|---|---|---|
| P0 本地 | 保留本轮坏结果，审核模板、mask、EOS契约；模型下载完成后独立核对完整权重与评测时hash | 校验收据、配置差异表；不宣称已做新推理 |
| P0 云端诊断 | 固定16～32个生成验证prompt，保存原始token ID、EOS概率/排名、首个分歧；同prompt比较adapter/merged | 明确是否EOS未学会、结束符识别差异、合并或数值路径差异；不得用最终测试定位故障 |
| P0 微型过拟合 | 固定8～32条训练样本，检查真实collator所有assistant/EOS label，观察训练样本能否干净答完 | 逐题人工检查+停止率/重复率/EM；若仍全到上限，停止完整训练并留证据 |
| P1 SFT质量门 | 只在诊断后固定一项修复；小规模Base与标准Instruct起点分开对照，其他条件尽量一致 | 同条件生成、主分数、停止率、简体检查；不能以改变停止上限/后处理制造收益 |
| P1 偏好复核 | 抽审规则负例，加入真实模型生成的错误/重复尾巴；来源与人工判断分栏 | 标记争议与排除理由，重新冻结新版本；不把规则复核称人工偏好批准 |
| P2 DPO收益 | 在已能正常答完的同一SFT起点，先比较温和lr/训练时长及beta；保留SFT对照 | 独立生成收益、保持能力、EOS与重复同时报告；预算内多种子，避免只看margin |
| P3 最终验收 | 配置选择完成后再运行冻结512题最终测试 | 无测试反馈调参；报告分来源CI、成本和局限 |

上述质量门是下一轮方案，不是本轮已达到的指标。短答案场景可预注册小诊断集自然结束率≥95%作为工程门槛，但它是人为约定，不保证语义正确；必须同时看EM/F1及逐题样例。若该门失败，自动跳过昂贵DPO/全量评测，保存失败证据；修复通过后，一次租机连续完成SFT、偏好对照、统一评测及备份。

标准 [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) 已经过指令后训练，可用作“初始化不同”的单独对照；需先固定实际提交，不把它悄悄替换当前Base后宣称DPO收益。生成停止与参数含义参照 [Transformers 4.56.2生成文档](https://huggingface.co/docs/transformers/v4.56.2/en/main_classes/text_generation)，adapter核对参照 [PEFT排障文档](https://huggingface.co/docs/peft/developer_guides/troubleshooting)。这些资料解释机制，不证明本轮唯一根因。

### 关于64-token上限的专门对照

固定同一批16～32个生成验证prompt，分别用32/64/128 token、同权重和greedy解码，记录答案首次出现位置、重复起点、原始结束token及自然结束率。若答案直到64以后才完整出现，是长度不足；若前几token已有答案、后续一直重复，增大上限只会延长坏输出。保持本轮64-token主结果，不用此诊断选择性替换评分。

## 10. 租服务器与备份操作建议

本轮记录支持24GiB单卡在当前BF16+LoRA设置下完成任务，不需仅因EM=0换更贵显卡。提前准备固定源码、数据、wheel/模型缓存并复用环境；先做短诊断再串行完整实验，减少反复安装。预留权重、checkpoint、合并模型和备份的共存空间；本轮完整模型ZIP约13.7GiB，不能只看250MiB轻量结果包。

先下载小结果及时分析，完整模型单独下载。云端数据是否能删，取决于离机完整模型已经通过CRC、逐成员SHA、评测权重身份和可恢复性检查；若仅有结果包或模型校验失败，不能认定checkpoint已安全保全。本轮后续完整模型校验已通过时，以第2节的验收记录为准；这不等于又执行了实际恢复推理。停止/释放前核对平台当前保留和计费规则，不能把旧实例截图当本实例永久承诺；本报告不自动删除云数据或购买存储。

每20分钟监控在模型验收、报告补充和GitHub推送全部完成后暂停，完成标记记录于本地忽略的outputs状态文件。监控执行时，临时文件不删除不改名；两次至少60秒稳定、中央目录与指定run身份、无写入者、全量CRC与成员SHA通过后才读取权重头。电脑关机/睡眠或Codex未运行会影响本地后续执行，应保持可运行环境；监控不代替外部备份。

## 11. 本地复现报告

独立分析环境依赖见 `requirements.analysis.txt`，另需数据转换用的固定OpenCC；使用现有Python即可，无需GPU或下载Base权重。Windows需Microsoft YaHei，Linux可安装Noto Sans CJK SC。命令从仓库根目录执行：

```powershell
python -m pip install -r requirements.analysis.txt opencc-python-reimplemented==0.1.7
python scripts/analyze_reading_run.py --archive "D:/download/reading-results-20261017-102118-cf7c00.zip"
python scripts/audit_reading_answer_tokens.py --archive "D:/download/reading-results-20261017-102118-cf7c00.zip"
# 长度核算生成后，再执行上面的analyze命令将其合入报告
python scripts/watch_reading_model.py
python -m unittest discover -s tests -p "test_reading_analysis.py"
```

首条分析命令只读验证ZIP并在忽略的outputs/imports中新建小文件导入目录；不执行归档源码、不反序列化pickle、不解压完整权重。后续沿用相同签名的验证收据，并重新核对导入文件。`watch_reading_model.py`仅检查一次，由Codex每20分钟调度；不是关闭终端后自动常驻的服务。

也可仅从已发布小型汇总重绘（不重新宣称验证原ZIP）：

```powershell
python scripts/render_reading_analysis.py
```

它输出8组PNG/SVG、Markdown、内嵌PNG的独立HTML、绘图环境记录和后续计划JSON。逐题CSV对可能被表格程序识别为公式的文本加前置引号，原始模型输出由ZIP保全，汇总不会把表格安全处理后的字符串当作重新评分输入。

## 12. 局限与展望

单种子、规则偏好、小型阅读任务和自定义评分不能代表通用中文能力。原始生成token ID、EOS概率、逐步KL、人工胜率、连续/恢复GPU等价性、服务端实际费用均未测。当前推断聚焦结束与重复，不能在缺少干预证据时认定某个库版本、EOS配置、硬件或数据集是唯一故障原因。

下一阶段的成果应是“可审计的故障定位 + 能干净作答的SFT基线 + 偏好目标与实际生成一致的对照”，随后再扩样本、多种子和更强偏好审核。保留此次负面结果，比只展示loss下降更能说明后训练实验需要怎样的质量门。
''')
    content='\n\n'.join(sections)+'\n';(report/'README.md').write_text(content,encoding='utf-8',newline='\n')
    import markdown
    body=markdown.markdown(content,extensions=['tables','fenced_code'])
    def embed(match):
        relative=match.group(1);path=(report/relative).resolve()
        if path.parent!=figures.resolve() or path.suffix!='.png':raise ValueError('Unexpected image path')
        return 'src="data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode('ascii')+'"'
    body=re.sub(r'src="([^"]+\.png)"',embed,body)
    document='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>全简体阅读后训练真实实验报告</title><style>body{font:16px/1.8 "Microsoft YaHei",sans-serif;max-width:1120px;margin:auto;padding:28px;color:#172033;background:#f8fafc}h1,h2,h3{line-height:1.4}h2{border-bottom:2px solid #cbd5e1;padding-top:24px}table{border-collapse:collapse;display:block;overflow:auto;background:white}td,th{border:1px solid #cbd5e1;padding:8px 12px}th{background:#e2e8f0}img{max-width:100%;height:auto;background:white}pre{overflow:auto;background:#e2e8f0;padding:16px}code{word-break:break-word}a{color:#1d4ed8}</style><body>'+body+'</body></html>'
    (report/'report.html').write_text(document,encoding='utf-8',newline='\n')
    (results/'plot-environment.json').write_text(json.dumps({'matplotlib':matplotlib.__version__,'numpy':np.__version__,'markdown':markdown.__version__,'chinese_font':font,'png_svg_pairs':8,'html_images_embedded':True},ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    plan={'schema_version':1,'status':'planned_not_executed','final_test_used_for_debugging':False,
        'priorities':['Verify complete models without running inference','16-32 validation prompt EOS/raw-token and adapter/merged diagnosis','8-32 training-example overfit with actual collator EOS audit','SFT generation quality gate before DPO','Human review plus generated-tail negatives; freeze new data','Controlled DPO and multi-seed evaluation','One frozen 512-question final test after selection'],
        'avoid':['Do not treat reference-prefix rate as EM','Do not silently trim outputs or increase token limit to claim repair','Do not automatically rent GPUs, buy storage, or delete cloud checkpoints']}
    (results/'next-experiments.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    return report


if __name__=='__main__':
    from data_contracts import read_jsonl
    p=ROOT/'results'/EXPERIMENT;s=json.loads((p/'summary.json').read_text(encoding='utf-8'))
    curves=json.loads((p/'training-curves.json').read_text(encoding='utf-8'))
    with (p/'per-question.csv').open(encoding='utf-8-sig',newline='') as h:
        questions=list(csv.DictReader(h))
    for q in questions:q['gold_answers']=json.loads(q['gold_answers'])
    with (p/'gpu-samples.csv').open(encoding='utf-8-sig',newline='') as h:gpu=[{k:float(v) for k,v in r.items()} for r in csv.DictReader(h)]
    data={f.stem:read_jsonl(f) for f in (ROOT/'data/reading_zh_hans_v2').glob('*.jsonl')}
    print(render_report(s,curves,questions,data,gpu))
