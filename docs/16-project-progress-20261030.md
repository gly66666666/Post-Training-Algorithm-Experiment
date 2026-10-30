# 2026-10-30 项目进展与下一次运行

## 目前完成到哪里

| 工作 | 已完成 | 仍缺少 |
|---|---|---|
| 简体中文数据 | CMRC2018/DRCD分来源，SFT3072、规则偏好1536对、验证256、最终测试512冻结；来源与跨度审查 | 规则负例仍非人工逐条偏好批准 |
| GPU实验 | 10月17日RTX3090训练、恢复、导出、五模型1280条独立预测及报告 | 生成质量失败，不能宣称模型已可用 |
| 失败诊断 | 标签3200条核对正确、答案可放入64token、EOS与另9行完全相等且冻结 | EOS概率、停止行为和修复效果的真实1.5B GPU对照 |
| 修复准备 | 只开放EOS单行；CPU学习/保存/合并/断点验证；自动质量门和失败备份 | 新SFT/DPO的真实分数 |
| 10月30日推进 | 增加安装前容量/输入预检、可续接的诊断模式、生产编排微型CPU整流程验证 | 上云执行；不自动租机或充值 |

已核对本地、下载目录和GitHub：本轮推进之前，最新提交仍为10月18日的`d70dc68`，没有新增真实GPU修复结果。10月18日的CPU概率提升是合成停止任务，绝不是1.5B中文阅读准确率。

## 本次新增什么

1. `scripts/preflight_quality.py`：先核对冻结数据各文件哈希、模型ZIP目录/声明身份或现存模型文件布局，再计算整个流程的预计磁盘峰值。失败时还未安装环境、下载Base或启动训练。ZIP预检不替代完整CRC/逐文件SHA；正式恢复仍做完整验证。
2. 磁盘预算按旧模型恢复、Base缓存、5组训练导出/最多2个checkpoint、完整模型备份、环境安装余量和剩余空间分别列出。已有恢复/训练文件按占用大小抵扣新增空间；这只是容量抵扣，不表示其权重已验真。
3. `--task diagnose`：只做原模型探针、一致性检查和32条微型两组对照。默认仍是完整流程；诊断通过后用相同输出目录去掉该参数即可续接正式SFT/DPO，复用完成的探针与检查点。不自动扩展、不循环试门槛。
4. `tests/check_quality_workflow_cpu.py`：用微型随机模型实际运行生产编排、探针、梯度检查点SFT、导出、失败门、再次执行及轻量备份。只替换源模型身份映射和CPU配置。合成参考答案故意长于64token，用于稳定触发失败，不能作为真实质量评测。
5. `check_cloud_ready.cmd`：Windows本机预检，可自动使用已有Codex随附Python；不安装训练环境、不解压大模型。

## 本机先运行

在项目目录运行：

```bat
check_cloud_ready.cmd "D:\download\reading-models-20261017-102118-cf7c00.zip"
```

默认文件名相同时可以直接运行 `check_cloud_ready.cmd`。报告保存在 `outputs/local-readiness/preflight.json`。本地通过只代表本地输入和本地磁盘条件通过；云服务器还会重新检查自己的空闲空间和CUDA。

本次已知备份的首次完整计划保守需要约 **62.33 GiB空闲空间**，包括8 GiB环境余量和12 GiB保留空间。原ZIP已占用空间不重复加进空闲需求。它是容量估算，不是实测峰值或费用账单；中途失败可能用得更少。建议约100GB数据盘。续跑会抵扣已占的恢复与训练文件，缓存/环境仍按保守余量计算。

## 上云一次完成诊断、训练、对照和评测

上传本次 `quality-ready-2026-10-30.zip` 和原始 `reading-models-20261017-102118-cf7c00.zip` 到 `/hy-tmp`。不要覆盖旧项目：

```bash
cd /hy-tmp
python -m zipfile -e quality-ready-2026-10-30.zip /hy-tmp/quality-work-20261030
cd /hy-tmp/quality-work-20261030/Post-Training-Algorithm-Experiment
bash start_quality_cloud.sh \
  --archive /hy-tmp/reading-models-20261017-102118-cf7c00.zip \
  --output-root outputs/quality-eos-session-20261030
```

执行顺序：输入/容量预检 → 国内源安装或复用环境 → Base/旧SFT/旧DPO同题32/64/128-token诊断 → adapter/merged一致性 → 两组微型训练 → 质量门 → 正式修复SFT → 质量门 → 两组低学习率DPO → 六模型各256题、分CMRC/DRCD/输出简体情况评测和图 → 轻量结果及完整模型备份。

如果云端旧模型目录仍在，使用 `--model-root /原项目/outputs/reading-hans-session` 替代 `--archive`，减少传输和恢复空间。固定版本环境可以复用 `--python /原项目/.venv-cu124/bin/python --setup never`；依赖不匹配会明确失败，不混用全局镜像环境。

如果本次只想先拿到诊断结果，可追加 `--task diagnose`；质量门通过后用同一命令去掉该参数继续，保持同一源码、配置、源路径和输出目录。如果微型质量门失败，先分析输出，不重复执行相同训练期待不同结果。

原门槛保持不变：微型训练题整段EM≥90%、自然停止≥95%、非空100%、重复度≤0.2且无其他保留token；正式SFT的32题验证EM≥50%，其余相同。阈值是未来验收目标，不是已经得到的分数。512题最终测试不用于本轮选择。

## 结果返回后继续什么

先看 `preflight.json`、`session-state.json`、`gates/` 和 `DIAGNOSIS.md`。重点判断EOS单行是否真正更新、自然停止是否恢复，以及答案正确性是否改善。微型门失败就不做正式训练；SFT门失败就不做DPO。SFT合格而DPO降分时保留SFT，分析规则负例与偏好目标，不能根据排序准确率宣称提升。

结果ZIP供分析，不足以恢复训练。保存原模型ZIP、新adapter/checkpoint和备份并校验，再在平台控制台关机。本流程不会自动关机、释放实例或停止计费。

更详细的质量门、退出码和备份边界见[10月18日操作说明](15-quality-diagnosis.md)。当前验收证据与限制见[本次进展记录](../experiments/2026-10-30-local-readiness/README.md)。
