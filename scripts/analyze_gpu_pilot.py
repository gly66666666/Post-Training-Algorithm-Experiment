#!/usr/bin/env python3
"""Rebuild this GPU pilot's report/charts from the published, small evidence bundle."""
import argparse
import base64
import csv
from datetime import datetime, timezone, timedelta
import hashlib
import json
import math
from pathlib import Path
import re
import statistics

ROOT = Path(__file__).resolve().parents[1]
RUN = "2026-10-16-gpu-pilot"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def split_history(history):
    """Use one authoritative history; remove exact duplicates, reject conflicts."""
    by_kind = {"train": {}, "eval": {}}
    for row in history:
        kind = "train" if "loss" in row else "eval" if "eval_loss" in row else None
        if kind is None:
            continue
        step = row.get("step")
        if type(step) is not int or step <= 0:
            raise ValueError("Invalid global step")
        for key, value in row.items():
            if isinstance(value, (float, int)) and not math.isfinite(value):
                raise ValueError(f"Non-finite metric: {key}")
        if step in by_kind[kind] and by_kind[kind][step] != row:
            raise ValueError(f"Conflicting {kind} records at step {step}")
        by_kind[kind][step] = row
    return tuple([rows[k] for k in sorted(rows)] for rows in by_kind.values())


def wilson_interval(successes, count, z=1.959963984540054):
    if count <= 0 or not 0 <= successes <= count:
        raise ValueError("Invalid binomial count")
    p = successes / count
    den = 1 + z*z/count
    center = (p + z*z/(2*count)) / den
    margin = z * math.sqrt(p*(1-p)/count + z*z/(4*count*count)) / den
    return [max(0., center-margin), min(1., center+margin)]


def resume_accounting(early_metrics, resumed_metrics, total_steps, resume_step):
    if not 0 < resume_step < total_steps:
        raise ValueError("Invalid resume interval")
    # Transformers 4.56.2 starts the scalar accumulator at zero but divides by
    # the restored absolute global step. Report a derived quantity, never edit raw metrics.
    return {
        "framework_reported_train_loss": resumed_metrics["train_loss"],
        "resumed_segment_step_mean": resumed_metrics["train_loss"] * total_steps / (total_steps-resume_step),
        "reconstructed_full_step_mean": (early_metrics["train_loss"] * resume_step + resumed_metrics["train_loss"] * total_steps) / total_steps,
        "trainer_runtime_seconds": early_metrics["train_runtime"] + resumed_metrics["train_runtime"],
        "scope": "Step-weighted reconstruction from call scalars; not corpus-token-weighted NLL or pure GPU kernel time",
    }


def table(headers, rows):
    return "| " + " | ".join(headers) + " |\n|" + "|".join("---" for _ in headers) + "|\n" + "\n".join("| " + " | ".join(str(v) for v in row) + " |" for row in rows)


def write_csv(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader(); writer.writerows(rows)


def assemble(evidence, repo):
    receipt = read_json(evidence / "archive_receipt.json")
    if not receipt["crc_all_members_passed"] or not receipt["backup_manifest_passed"]:
        raise ValueError("Unverified input")
    run = read_json(evidence / "success_run.json")
    calls = read_json(evidence / "observations.json")
    stages = {}
    for stage in ("sft", "dpo"):
        folder = evidence / stage
        manifest = read_json(folder / "run_manifest.json")
        config = read_json(folder / "run_config.json")
        state = read_json(folder / "trainer_state.json")
        train, evaluation = split_history(read_json(folder / "trainer_log_history.json"))
        total = state["max_steps"]
        if state["global_step"] != total or [r["step"] for r in train] != list(range(1,total+1)):
            raise ValueError("Incomplete step history")
        count = manifest["n_samples"]
        effective = config["effective_training"]
        batch = effective["per_device_train_batch_size"] * effective["gradient_accumulation_steps"]
        if math.ceil(count/batch)*effective["num_train_epochs"] != total:
            raise ValueError("Unexpected step/sample accounting")
        accounting = resume_accounting(calls["trainer_calls"][stage+"-stop-at-2"],
            calls["trainer_calls"][stage+"-resume-and-merge"], total, 2)
        accounting["rounded_logged_step_mean"] = statistics.mean(r["loss"] for r in train)
        accounting["processed_examples_per_trainer_second"] = count/accounting["trainer_runtime_seconds"]
        if stage == "dpo":
            for row in evaluation:
                n = 16; k = round(row["eval_rewards/accuracies"]*n)
                row.update(preference_correct=k, preference_count=n, wilson95=wilson_interval(k,n))
        stages[stage] = {"train": train, "eval": evaluation, "manifest": manifest, "config": config,
            "state": {k:v for k,v in state.items() if k != "log_history"}, "accounting": accounting,
            "checkpoints": read_json(folder / "checkpoints.json")}
    timeline = []
    for step in run["steps"]:
        row = dict(step)
        row["seconds"] = (datetime.fromisoformat(row["finished_utc"])-datetime.fromisoformat(row["started_utc"])).total_seconds()
        row["group"] = ("安装环境" if step["name"] in ("create-venv","bootstrap-pip","install-torch-cu124","install-profile")
            else "SFT 首段（含首次下载）" if step["name"] == "sft-stop-at-2"
            else "SFT 恢复及导出" if step["name"] == "sft-resume-and-merge"
            else "DPO 首段" if step["name"] == "dpo-stop-at-2"
            else "DPO 恢复及导出" if step["name"] == "dpo-resume-and-merge"
            else "恢复与导出校验" if "validate-checkpoint" in step["name"] or "verify-export" in step["name"]
            else "训练前检查")
        timeline.append(row)
    inventory = read_json(evidence / "archive_inventory.json")
    storage = {}
    for row in inventory:
        name=row["path"]
        category=("merged 完整模型" if "/merged/" in name and name.endswith(".safetensors")
            else "LoRA 权重（含检查点）" if name.endswith(".safetensors")
            else "optimizer 状态" if name.endswith("optimizer.pt")
            else "其他状态、数据与代码")
        storage[category]=storage.get(category,0)+row["bytes"]
    data_manifest=read_json(evidence/"data_manifest.json")
    data_stats=[]; group_sets={}; answers={}
    for name, spec in data_manifest["files"].items():
        path=repo/"data/mini_zh"/name
        raw=path.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=spec["sha256"]:
            raise ValueError("Data digest changed: "+name)
        rows=[json.loads(line) for line in raw.decode("utf-8").splitlines() if line]
        if len(rows)!=spec["rows"]:raise ValueError("Row count changed")
        group_sets[name]={r["group_id"] for r in rows}
        data_stats.append({"file":name,"rows":len(rows),"groups":len(group_sets[name]),"kind":spec["kind"],"sha256":spec["sha256"]})
        if name=="pref_train.jsonl":
            def text(value):return value if isinstance(value,str) else "".join(m["content"] for m in value)
            answers={"chosen_characters":[len(text(r["chosen"])) for r in rows],"rejected_characters":[len(text(r["rejected"])) for r in rows]}
    for a,ga in group_sets.items():
        for b,gb in group_sets.items():
            if a<b and ga & gb:raise ValueError("Cross-split paragraph leakage")
    source_audit=[]
    for row in read_json(evidence/"source_hashes.json"):
        # Publication-time documentation may change without changing training.
        # Keep archived documentation hashes, but enforce equality for runtime
        # code/config/templates/data and dependency specifications only.
        if (row["path"].startswith(("scripts/","configs/","templates/","data/")) or row["path"].startswith("requirements")) and not row["path"].endswith(".md"):
            path=repo/row["path"]
            matched=path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest()==row["sha256"]
            source_audit.append({**row,"workspace_matches":matched})
    if not all(r["workspace_matches"] for r in source_audit):raise ValueError("Training source differs from the backup")
    runs=read_json(evidence/"runs.json")
    elapsed=(datetime.fromisoformat(run["finished_utc"])-datetime.fromisoformat(run["started_utc"])).total_seconds()
    observed_window=(datetime.fromisoformat(run["finished_utc"])-datetime.fromisoformat(runs[0]["started_utc"])).total_seconds()
    return {"experiment_date":"2026-10-16","analysis_date":datetime.now(timezone(timedelta(hours=8))).date().isoformat(),
        "scope":"One Chinese engineering pilot; no independent generation evaluation",
        "receipt":receipt,"run":run,"stages":stages,"timeline":timeline,"storage_bytes":storage,
        "data":data_stats,"answer_lengths":answers,"source_audit":source_audit,
        "cuda":read_json(evidence/"cuda.json"),"weight_headers":read_json(evidence/"weight_headers.json"),
        "adapters":read_json(evidence/"adapter_analysis.json"),"observations":calls,
        "preparation":read_json(evidence/"trainer_preparation.json"),
        "runs":runs,"success_wall_seconds":elapsed,"observed_run_window_seconds":observed_window,
        "trainer_runtime_seconds":sum(s["accounting"]["trainer_runtime_seconds"] for s in stages.values()),
        "cost_estimates_cny_at_assumed_3_per_hour":{"success_window":elapsed/3600*3,"observed_run_window":observed_window/3600*3},
        "not_measured":["generation EM/character F1","Base/SFT/DPO generation comparison","human/LLM-judge win rate",
            "peak GPU memory/utilization/power","host driver/CPU/RAM snapshot","GPU continuous-vs-resumed parameter equivalence","actual billing"]}


def draw(summary, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    import numpy as np
    font=Path("C:/Windows/Fonts/msyh.ttc")
    if font.exists():font_manager.fontManager.addfont(str(font));plt.rcParams["font.family"]=font_manager.FontProperties(fname=str(font)).get_name()
    else:plt.rcParams["font.sans-serif"]=["Noto Sans CJK SC","WenQuanYi Zen Hei","DejaVu Sans"]
    plt.rcParams.update({"axes.unicode_minus":False,"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"svg.fonttype":"path","axes.titlepad":12})
    blue,orange,green="#2563a7","#d97728","#23876b"
    figures=[]
    def save(fig,name):
        fig.savefig(folder/(name+".png"),dpi=180,bbox_inches="tight",facecolor="white")
        svg=folder/(name+".svg")
        fig.savefig(svg,bbox_inches="tight",facecolor="white")
        # Matplotlib puts spaces before path-data newlines; normalize them for Git.
        svg.write_text("\n".join(line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines())+"\n",encoding="utf-8",newline="\n")
        plt.close(fig);figures.append(name)
    fig,axes=plt.subplots(3,2,figsize=(12.5,11),layout="constrained")
    for col,stage in enumerate(("sft","dpo")):
        rows=summary["stages"][stage]["train"];steps=[r["step"] for r in rows]
        for row,(key,title) in enumerate((("loss","逐步训练损失"),("learning_rate","记录的学习率"),("grad_norm","梯度范数"))):
            ax=axes[row,col];ax.plot(steps,[r[key] for r in rows],"o-",color=blue if col==0 else orange,ms=4)
            ax.axvline(2.5,color="#888",ls="--",lw=1,label="第 2 步后恢复")
            if stage=="dpo" and key=="loss":ax.axhline(math.log(2),color=green,ls=":",label="ln(2)")
            ax.set(title=stage.upper()+" · "+title,xlabel="优化器全局步数",xticks=[1,2,4,8,12,16]);ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle("训练诊断：每阶段 16 步，恢复边界之后继续原日程",fontsize=16)
    save(fig,"training_diagnostics")
    fig,axes=plt.subplots(2,2,figsize=(12,8.5),layout="constrained")
    sft=summary["stages"]["sft"]["eval"];dpo=summary["stages"]["dpo"]["eval"]
    for ax,rows,key,title,color in ((axes[0,0],sft,"eval_loss","SFT 验证损失（16 题）",blue),(axes[0,1],sft,"eval_mean_token_accuracy","SFT 教师强制 token 准确率",blue),(axes[1,0],dpo,"eval_loss","DPO 验证损失（16 对）",orange)):
        ax.plot([r["step"] for r in rows],[r[key]*(100 if "accuracy" in key else 1) for r in rows],"o-",color=color)
        ax.set(title=title,xlabel="全局步数",xticks=[r["step"] for r in rows]);ax.grid(alpha=.2)
    axes[0,1].set_ylabel("%（不是生成 EM）")
    axes[1,0].axhline(math.log(2),ls=":",color=green,label="ln(2)");axes[1,0].legend()
    vals=[r["eval_rewards/accuracies"]*100 for r in dpo]
    intervals=[r["wilson95"] for r in dpo]
    axes[1,1].errorbar([r["step"] for r in dpo],vals,yerr=[[v-lo*100 for v,(lo,hi) in zip(vals,intervals)],[hi*100-v for v,(lo,hi) in zip(vals,intervals)]],fmt="o-",capsize=5,color=orange)
    axes[1,1].axhline(50,color="#888",ls="--");axes[1,1].set(title="DPO 相对奖励排序准确率 · Wilson 95% 区间",xlabel="全局步数",ylabel="%（每次 n=16）",ylim=(0,100),xticks=[4,8,12,16]);axes[1,1].grid(alpha=.2)
    fig.suptitle("验证指标：没有独立生成预测，不能替代模型能力评测",fontsize=15)
    save(fig,"validation_metrics")
    fig,axes=plt.subplots(1,3,figsize=(15,4.5),layout="constrained")
    train=summary["stages"]["dpo"]["train"]
    for key,label,color in (("rewards/chosen","chosen",blue),("rewards/rejected","rejected",orange)):
        axes[0].plot([r["step"] for r in train],[r[key] for r in train],"o-",label=label,color=color,ms=3)
    axes[0].set(title="训练相对奖励",xlabel="步数");axes[0].legend()
    axes[1].plot([r["step"] for r in dpo],[r["eval_rewards/margins"] for r in dpo],"o-",color=green)
    axes[1].axhline(0,color="#888",ls=":");axes[1].set(title="验证奖励 margin",xlabel="步数",xticks=[4,8,12,16])
    for key,label,color in (("eval_logps/chosen","chosen",blue),("eval_logps/rejected","rejected",orange)):
        axes[2].plot([r["step"] for r in dpo],[r[key] for r in dpo],"o-",label=label,color=color)
    axes[2].set(title="验证回答 log-prob 总和",xlabel="步数",xticks=[4,8,12,16]);axes[2].legend()
    for ax in axes:ax.grid(alpha=.2)
    fig.suptitle("DPO 信号很弱：margin 约千分位，log-prob 含回答长度效应",fontsize=14)
    save(fig,"dpo_signals")
    grouped={}
    for r in summary["timeline"]:grouped[r["group"]]=grouped.get(r["group"],0)+r["seconds"]
    fig,axes=plt.subplots(1,2,figsize=(13,5.8),layout="constrained")
    labels=list(grouped);values=[grouped[k]/60 for k in labels]
    axes[0].barh(labels,values,color=[blue if i%2==0 else orange for i in range(len(labels))]);axes[0].invert_yaxis();axes[0].set(title="成功流程的子进程墙钟耗时",xlabel="分钟")
    for i,v in enumerate(values):axes[0].text(v+.04,i,f"{v:.2f}",va="center")
    axes[0].set_xlim(0,max(values)*1.18)
    labels=["成功流程总墙钟","Trainer.train 累计"]
    values=[summary["success_wall_seconds"],summary["trainer_runtime_seconds"]]
    axes[1].bar(labels,values,color=[blue,green]);axes[1].set(title="Trainer 计时是流程耗时的子集",ylabel="秒")
    for i,v in enumerate(values):axes[1].text(i,v+15,f"{v:.2f}",ha="center")
    axes[1].set_ylim(0,max(values)*1.18)
    fig.suptitle("成本瓶颈主要是环境与首次模型准备；Trainer 计时也含评估/保存",fontsize=14)
    save(fig,"runtime_breakdown")
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout="constrained")
    names=[r["file"].replace(".jsonl","") for r in summary["data"]]
    counts=[r["rows"] for r in summary["data"]]
    axes[0].barh(names,counts,color=blue);axes[0].invert_yaxis();axes[0].set(title="六个互斥段落集合 · 共 296 条记录",xlabel="记录数量（偏好按对计）")
    for i,v in enumerate(counts):axes[0].text(v+1,i,str(v),va="center")
    lengths=summary["answer_lengths"]
    bins=np.arange(0,max(lengths["chosen_characters"]+lengths["rejected_characters"])+6,5)
    axes[1].hist([lengths["chosen_characters"],lengths["rejected_characters"]],bins=bins,label=["chosen","rejected"],color=[blue,orange]);axes[1].set(title="64 对训练回答长度",xlabel="字符数",ylabel="数量");axes[1].legend()
    save(fig,"data_composition")
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout="constrained")
    storage=summary["storage_bytes"]
    labels=list(storage);vals=[storage[k]/2**30 for k in labels]
    axes[0].barh(labels,vals,color=[blue,orange,green,"#888"]);axes[0].invert_yaxis();axes[0].set(title="备份体积来源",xlabel="GiB")
    for i,v in enumerate(vals):axes[0].text(v+.02,i,f"{v:.3f}",va="center")
    axes[0].set_xlim(0,max(vals)*1.2)
    prep=summary["preparation"];names=[k for k in prep if isinstance(prep[k],dict) and "max_tokens" in prep[k]]
    axes[1].barh(names,[prep[k]["max_tokens"] for k in names],color=green);axes[1].invert_yaxis();axes[1].axvline(1536,color=orange,ls="--",label="配置上限 1536")
    axes[1].set(title="实际最长序列与配置上限",xlabel="token");axes[1].legend(loc="lower right")
    save(fig,"storage_and_tokens")
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    for ax,stage in zip(axes,("sft","dpo")):
        a=summary["stages"][stage]["accounting"]
        labels=["框架恢复后汇总","重构全 16 步均值","恢复段 14 步均值"]
        values=[a["framework_reported_train_loss"],a["reconstructed_full_step_mean"],a["resumed_segment_step_mean"]]
        ax.bar(range(3),values,color=["#999",blue,green]);ax.set(title=stage.upper()+" 损失口径审计",xticks=range(3),xticklabels=labels,ylabel="按步骤计的平均损失",ylim=(0,max(values)*1.22))
        ax.tick_params(axis="x",labelsize=8)
        for i,v in enumerate(values):ax.text(i,v+.02*max(values),f"{v:.6f}",ha="center",fontsize=9)
    fig.suptitle("恢复调用只累计新损失，但 train_loss 除以绝对 global_step",fontsize=14)
    save(fig,"resume_metric_accounting")
    return figures


def render(summary, repo, report, figures_dir):
    s,d=summary["stages"]["sft"],summary["stages"]["dpo"]
    f=lambda x:f"{x:.6f}"
    data_rows=[[r["file"],r["rows"],r["groups"],r["kind"]] for r in summary["data"]]
    metric_rows=[]
    for name,v in (("SFT",s),("DPO",d)):
        a=v["accounting"]
        metric_rows.append([name,len(v["train"]),f(a["framework_reported_train_loss"]),f(a["reconstructed_full_step_mean"]),f(v["eval"][-1]["eval_loss"]),f'{a["trainer_runtime_seconds"]:.4f}'])
    timing_rows=[[r["name"],f'{r["seconds"]:.0f}',r["status"]] for r in summary["timeline"]]
    eval_rows=[[r["step"],f(r["eval_loss"]),f'{r["preference_correct"]}/16',f'{r["eval_rewards/accuracies"]*100:.2f}%',f'{r["wilson95"][0]*100:.1f}%–{r["wilson95"][1]*100:.1f}%',f(r["eval_rewards/margins"])] for r in d["eval"]]
    versions=summary["cuda"]["versions"]
    settings=[]
    for key in ("per_device_train_batch_size","gradient_accumulation_steps","learning_rate","num_train_epochs","warmup_ratio","gradient_checkpointing"):
        settings.append([key,s["config"]["effective_training"].get(key),d["config"]["effective_training"].get(key)])
    context={
        "analysis_date":summary["analysis_date"],"archive_name":summary["receipt"]["archive_name"],
        "source_count":len(summary["source_audit"]),"source_hash_count":len(read_json(report/"evidence/source_hashes.json")),
        "data_table":table(["文件","记录数","独立段落数","用途"],data_rows),
        "metric_table":table(["阶段","优化器步数","框架原始 train_loss","重构全程步均值","最终验证 loss","两段 Trainer 计时/秒"],metric_rows),
        "eval_table":table(["步数","DPO 验证 loss","正确相对排序","准确率","Wilson 95% 区间","奖励 margin"],eval_rows),
        "time_table":table(["成功流程步骤","墙钟秒数","状态"],timing_rows),
        "versions_table":table(["组件","实测版本"],[["Python",summary["cuda"]["python"]]]+[[k,v] for k,v in versions.items()]),
        "settings_table":table(["参数","SFT","DPO"],settings),
        "wall_seconds":str(int(summary["success_wall_seconds"])),"observed_seconds":str(int(summary["observed_run_window_seconds"])),
        "trainer_seconds":f'{summary["trainer_runtime_seconds"]:.4f}',
        "trainer_share":f'{summary["trainer_runtime_seconds"]/summary["success_wall_seconds"]*100:.2f}',
        "success_cost":f'{summary["cost_estimates_cny_at_assumed_3_per_hour"]["success_window"]:.3f}',
        "observed_cost":f'{summary["cost_estimates_cny_at_assumed_3_per_hour"]["observed_run_window"]:.3f}',
        "sft_rate":f'{s["accounting"]["processed_examples_per_trainer_second"]:.3f}',"dpo_rate":f'{d["accounting"]["processed_examples_per_trainer_second"]:.3f}',
        "sft_reconstructed":f(s["accounting"]["reconstructed_full_step_mean"]),"dpo_reconstructed":f(d["accounting"]["reconstructed_full_step_mean"]),
        "sft_resumed":f(s["accounting"]["resumed_segment_step_mean"]),"dpo_resumed":f(d["accounting"]["resumed_segment_step_mean"]),
        "sft_sha":summary["adapters"]["sft"]["adapter_export_sha256"],"dpo_sha":summary["adapters"]["dpo"]["adapter_export_sha256"],
        "memory_gib":f'{summary["cuda"]["memory_gib"]:.2f}',"backup_gib":f'{summary["receipt"]["bytes"]/2**30:.3f}',
        "lora_ratio":f'{18464768/1543714304*100:.3f}',
        "storage_table":table(["类别","GiB","占未压缩载荷"],[[k,f'{v/2**30:.3f}',f'{v/summary["receipt"]["uncompressed_bytes"]*100:.2f}%'] for k,v in summary["storage_bytes"].items()]),
        "tests":str(summary["observations"]["offline_tests"]["count"]),
        "source_mismatch_count":str(sum(not r["workspace_matches"] for r in summary["source_audit"])),
    }
    template=(repo/"templates/gpu_pilot_report.md").read_text(encoding="utf-8")
    text=re.sub(r"\{\{(\w+)\}\}",lambda m:str(context[m[1]]),template)
    if "{{" in text:raise ValueError("Unresolved report field")
    (report/"README.md").write_text(text,encoding="utf-8")
    import markdown
    body=markdown.markdown(text,extensions=["tables","fenced_code","toc","sane_lists"])
    def embed(match):
        path=(report/match[1]).resolve()
        if path.suffix.lower()!=".png" or not path.is_relative_to(repo):raise ValueError("Unexpected report image")
        return 'src="data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode()+ '"'
    body=re.sub(r'src="([^"]+)"',embed,body)
    css="""body{margin:0;background:#edf2f7;color:#172b3a;font:16px/1.8 'Microsoft YaHei',sans-serif}main{max-width:1100px;margin:28px auto;background:white;padding:46px 56px;border-radius:12px;box-shadow:0 10px 40px #20304015}h1{font-size:30px;line-height:1.5;color:#173e61}h2{margin-top:48px;border-bottom:2px solid #e4edf5;padding-bottom:10px;color:#23587b}h3{margin-top:30px}a{color:#246aa0}p,li{overflow-wrap:anywhere}table{border-collapse:collapse;width:100%;font-size:13px;margin:20px 0;display:block;overflow:auto}th,td{border:1px solid #d9e2ea;padding:9px 12px;text-align:left}th{background:#edf5fb}tr:nth-child(even){background:#f8fafc}img{max-width:100%;height:auto;border:1px solid #e2e8ef;border-radius:6px}pre{background:#142b3b;color:#e7f0f7;padding:20px;overflow:auto;border-radius:6px;font-size:13px}code{font-family:Consolas,monospace}blockquote{margin:20px 0;padding:10px 20px;border-left:4px solid #d49435;background:#fff8e9}.toc{background:#f0f6fa;padding:16px 26px;border-radius:6px}.toc ul{margin-top:0}.badge{font-size:13px;color:#4f6c81}@media(max-width:760px){main{margin:0;padding:24px 18px}h1{font-size:24px}}@media print{body{background:white}main{box-shadow:none;margin:0;padding:0;max-width:none}h2{break-after:avoid}img,pre{break-inside:avoid}a{color:inherit}}"""
    html='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>中文 SFT→DPO GPU 实验报告</title><style>'+css+'</style><main><div class="badge">真实运行数据 · 2026-10-16 实验 · 离线图表已内嵌</div>'+body+'</main></html>'
    (report/"report.html").write_text(html,encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,default=ROOT)
    parser.add_argument("--evidence",type=Path)
    args=parser.parse_args();repo=args.repo.resolve()
    report=repo/"experiments"/RUN; evidence=args.evidence or report/"evidence"
    summary=assemble(evidence,repo)
    figures=repo/"figures"/RUN;results=repo/"results"/RUN
    figures.mkdir(parents=True,exist_ok=True);results.mkdir(parents=True,exist_ok=True)
    write_csv(results/"train_steps.csv",[{"stage":stage,**row} for stage,value in summary["stages"].items() for row in value["train"]])
    write_csv(results/"evaluation.csv",[{"stage":stage,**{k:v for k,v in row.items() if k!="wilson95"}} for stage,value in summary["stages"].items() for row in value["eval"]])
    write_csv(results/"runtime.csv",summary["timeline"])
    write_csv(results/"data_splits.csv",summary["data"])
    write_csv(results/"storage.csv",[{"category":k,"bytes":v,"gib":v/2**30} for k,v in summary["storage_bytes"].items()])
    (results/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding="utf-8")
    names=draw(summary,figures)
    render(summary,repo,report,figures)
    print(json.dumps({"report":str(report/"README.md"),"html":str(report/"report.html"),"figure_pairs":len(names),"sft_step_mean":summary["stages"]["sft"]["accounting"]["reconstructed_full_step_mean"],"dpo_step_mean":summary["stages"]["dpo"]["accounting"]["reconstructed_full_step_mean"]},ensure_ascii=False))


if __name__=="__main__":main()
