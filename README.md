# Post-Training Algorithm Experiment

## 小语言模型 SFT → DPO 后训练对比实验

**10月31日环境更新：上云包包含Linux一键脚本；自动流程已改为先实测并优先复用现有环境，不因CUDA/PyTorch小版本标签不同而重建。** `bash check_cloud_environment.sh`只检查、零安装；`bash start_quality_cloud.sh`完整执行。缺小包时继承并锁住已有Torch/CUDA大依赖，只在独立子环境补齐；确有核心运行/恢复限制才使用备用环境。[直接运行与环境策略](docs/17-environment-reuse.md) · [本机验收范围](experiments/2026-10-31-environment-reuse/README.md)。

**10月30日进展：暂无新的真实1.5B GPU修复成绩；本机继续完成了生产编排微型CPU整流程、失败后缓存续跑和备份验证，并新增安装前输入/容量预检。** [当前进展与验收边界](experiments/2026-10-30-local-readiness/README.md) · [最新上云操作说明](docs/16-project-progress-20261030.md)。本机先运行 `check_cloud_ready.cmd`；完整流程保守要求约62.33 GiB空闲空间，空间不足会在安装环境前退出。新增 `--task diagnose` 可先只做诊断与微型对照，再在同目录续接完整流程；默认仍一次完成正式训练、对照与评测。使用本次新包及独立输出目录，保留旧数据和旧结果。

**10月18日新增诊断：已确认 EOS 输出行与另外9个保留 token 完全相同且被冻结，真实3200条SFT标签检查通过；微型CPU修复对照及生产入口暂停恢复通过。真实1.5B修复效果待GPU质量门验收。** [诊断报告和图](experiments/2026-10-18-eos-diagnosis/README.md) · [独立HTML](experiments/2026-10-18-eos-diagnosis/report.html) · [诊断/失败分支一键操作说明](docs/15-quality-diagnosis.md)。

**下一次租机使用新入口** `bash start_quality_cloud.sh --archive /hy-tmp/reading-models-20261017-102118-cf7c00.zip`：复用国内源环境 → 原模型32/64/128 token探测 → adapter/merged一致性 → 32条微型双组修复对照 → 质量门 → 正式SFT → 质量门 → 两组低学习率DPO → 六模型各256题验证 → 结果/模型备份。关卡失败跳过依赖训练并保存证据，最终512题保持封存。建议100GB数据盘；不会自动关机。本机检查：`run_local_diagnostics.cmd`。后文 `start_reading_cloud.sh` 等入口用于复现旧流程，不带本次新质量门。

基于 **Qwen2.5-1.5B Base + LoRA**，构建“监督微调 → 自建偏好数据 → DPO → 独立评测 → 消融分析”的实验流水线，研究小模型偏好优化的收益、数据质量影响与失败条件。

**当前状态（2026-10-18）：扩容全简体数据上的单卡 GPU 训练、恢复和五模型生成对照已完成；生成质量未通过。** 本轮实际为 **RTX 3090 24GB**，3072条SFT、1536对规则偏好，SFT与主DPO各384步，另有学习率和768步对照。五模型共1280条预测全部用满64-token上限，EM均为0；SFT有较多正确答案前缀，但随后重复，DPO没有改善结束行为。不能把工程成功或99.22%的教师强制偏好排序分数当作可用回答。

本轮结果：[完整中文实验报告](experiments/2026-10-17-reading-hans-run/README.md) · [独立离线HTML](experiments/2026-10-17-reading-hans-run/report.html) · [汇总JSON](results/2026-10-17-reading-hans-run/summary.json) · [逐题CSV](results/2026-10-17-reading-hans-run/per-question.csv) · [后续实验计划](results/2026-10-17-reading-hans-run/next-experiments.json)。含8组PNG/SVG、同条件评分与配对置信区间重算、真实训练与设备曲线、可重建分析脚本。

| 本轮模型（同256题生成验证） | EM | 字符F1 | 触及64-token上限 |
|---|---:|---:|---:|
| Base | 0 | 4.4912 | 256/256 |
| SFT | 0 | 6.6119 | 256/256 |
| DPO，lr=5e-6，384步 | 0 | 5.2957 | 256/256 |
| DPO，lr=1e-5，384步 | 0 | 5.0812 | 256/256 |
| DPO，lr=5e-6，768步 | 0 | 4.8154 | 256/256 |

![独立生成验证与配对差值](figures/2026-10-17-reading-hans-run/01-quality.png)

**优先工作：定位答案结束/EOS、重复和adapter/merged一致性，建立SFT生成质量门，再做DPO。** 已用实际tokenizer核算：生成验证的全部297个参考答案最长含EOS仅17token，训练答案最长含EOS34token，均可放入64。当前大量答案前缀后持续重复，不能直接靠加长上限修复。512道最终测试尚未运行，保持冻结。轻量结果ZIP已完整校验；完整模型正式ZIP已于10月18日通过275成员全CRC与逐文件SHA校验；四组评测权重、最终adapter/checkpoint、tokenizer和恢复文件已核对，见[完整模型验收](results/2026-10-17-reading-hans-run/model-verification.json)。10月17日临时文件的CRC失败保留为[已解决的历史事件](results/2026-10-17-reading-hans-run/model-download-check.json)。本轮没有新增推理或GPU恢复等价性实验；下载监控随本次交付完成后暂停。

前轮128条SFT/64对规则偏好、每阶段16步的RTX 4090工程预实验保留为历史记录：[2026-10-16报告](experiments/2026-10-16-gpu-pilot/README.md)。它没有独立生成结果，不能与本轮分数直接当作算法提升比较；CPU连续/恢复参数差异为0也不证明本轮GPU等价性。

2026-10-15 基础工程验收通过 19 项标准库测试、8 份 API 配置检查、真实 tokenizer 检查和 CPU 参考后端的 SFT/DPO 恢复对照；连续/恢复到第 4 步的 adapter 参数差异均为 0。具体环境、证据和验证边界见 [工程验收记录](experiments/2026-10-15-engineering-verification.md)。

2026-10-16 补充 CUDA 12.4 独立依赖方案：保留平台 PyTorch 2.5.1 镜像，在虚拟环境安装 PyTorch 2.6.0 与配套训练库。本地 CPU 直接运行生产入口的 SFT/DPO 恢复对照均通过；同时检查旧版 TRL 的 prompt 截断、额外 EOS 和不支持的消融，详见 [适配验收记录](experiments/2026-10-16-cu124-compatibility.md)。真实 Linux GPU 两阶段运行与恢复已通过，本轮实际环境和边界见 [GPU 实验报告](experiments/2026-10-16-gpu-pilot/README.md)；此前 CPU 参数差异为 0 的证据不等于 GPU 连续/恢复等价性实验。

**全简体扩容版已运行（2026-10-17，生成质量问题待修复）：** [一键上云完整操作说明](docs/14-reading-cloud.md) · [数据卡和来源](data/reading_zh_hans_v2/README.md) · [冻结数据清单](data/reading_zh_hans_v2/manifest.json) · [简体升级与验收说明](experiments/2026-10-17-reading-hans-preparation.md) · [全量自动审核/验收](experiments/2026-10-17-reading-hans-preparation.json)。

| 新数据 | CMRC2018 简体 | DRCD 已转简体 | 总量 |
|---|---:|---:|---:|
| SFT 训练 | 1024 | 2048 | 3072 |
| 偏好训练 | 512 | 1024 | 1536 对 |
| SFT 验证 / 偏好验证 | 各 64 | 各 64 | 各 128 |
| 生成验证 | 128 | 128 | 256 |
| 最终测试 | 256 | 256 | 512 |

全部 5632 条的材料、问题、全部参考答案、chosen/rejected 及 1664 对审核表统一转为简体；固定 OpenCC tw2s 0.1.7 并重复转换到稳定。重新核对原始与转换后答案跨度、来源、哈希和跨集合隔离，旧 296 条 mini 材料全部排除。CMRC/DRCD 来源与原始版本继续分别保留。新冻结版本 `reading_zh_hans_v2` 不混用旧版检查点，默认输出改为 `outputs/reading-hans-session`。偏好是经过来源、跨度、别名、长度、问法等自动风险审核的规则负例，**没有逐条人工偏好批准**；完整复核表和各来源许可证随数据提供。

复现本轮请使用本段全简体入口；下一轮应先按[真实结果报告](experiments/2026-10-17-reading-hans-run/README.md)的P0诊断与质量门计划修复问题。后文旧mini命令保留为历史工程示例。

本机双击 `prepare_local.cmd`。服务器执行 **`bash start_reading_cloud.sh`**（`bash start_next_session.sh`、`bash start_cloud_cn.sh` 默认同样进入扩容版），一次完成：国内源安装/复用环境 → 新训 3072 条 SFT → 同一起点的三组 1536 对 DPO 对照 → 五模型各 256 题生成评测 → 分 CMRC/DRCD 报告、主/辅助分数及繁体输出统计 → 自动轻量结果和完整模型备份。此次从固定 Base 新训，**不需要上传旧 7.5 GiB 模型包**。

默认环境/训练/评测子进程预算 180 分钟，完整备份另需时间；不会自动关机。完整模型 ZIP 会另占磁盘空间，空间不足会明确失败并保留模型。512 道最终测试只在显式 `--task evaluate --final-test` 时生成。完整命令、失败续跑、保存及退出见 [操作说明](docs/14-reading-cloud.md)。

旧小集上的四组 DPO 消融和候选采样保留为历史预实验方案：[旧 mini 操作说明](docs/13-next-session.md)。使用 `bash start_next_session.sh --pilot` 执行；其数据规模及预期指标不能当作扩容版结果。

仓库：[gly66666666/Post-Training-Algorithm-Experiment](https://github.com/gly66666666/Post-Training-Algorithm-Experiment)

## 阅读导航

- [1. 背景、意义、目标与当前完成度](#overview)
- [2. 方法流程与阶段产物](#pipeline)
- [3. 目录与逐文件说明](#files)
- [4. 环境和依赖](#environment)
- [5. 本地检查与云端冒烟](#quickstart)
- [6. 数据格式与玩具统计](#data)
- [7. SFT 实现与参数](#sft)
- [8. 偏好数据构造计划](#preferences)
- [9. DPO 实现与参数](#dpo)
- [10. 训练产物和复现记录](#artifacts)
- [11. 评测、结果与消融](#evaluation)
- [12. 限制、后续工作与展望](#limitations)
- [13. Git 管理与协作](#git)
- [14. 文档和参考资料](#references)

重点阅读：[项目背景](#background) · [项目意义](#significance) · [未来展望](#outlook)。

<a id="overview"></a>
## 1. 背景、意义、目标与当前完成度

<a id="background"></a>
### 1.1 项目背景：从预训练能力到可用的回答行为

语言模型预训练主要学习“根据前文预测后续 token”，从大量文本中获得语言、知识和一定的推理能力。这个目标并不直接保证模型遵循 JSON、字数、关键词等约束，也不保证回答正确、有用、简洁，或在安全拒答与正常回答之间取得合理平衡。因此，已有知识基础还需要通过后训练转化为稳定的任务行为。

本项目选择 [Qwen2.5-1.5B Base](https://huggingface.co/Qwen/Qwen2.5-1.5B) 作为研究起点，以小模型和 LoRA 降低实验门槛，分阶段观察行为如何变化：

| 方法 | 提供的学习信号 | 本项目中的职责 |
|---|---|---|
| SFT（监督微调） | 问题与高质量示范答案 | 学习任务格式、指令遵循和合理回答方式 |
| DPO（直接偏好优化） | 同题的 chosen / rejected 答案对 | 在 SFT 起点上调整回答偏好，研究收益与副作用 |
| LoRA（低秩适配） | 冻结基座，仅训练附加的低秩参数 | 用于 SFT 和 DPO，减少可训练参数量及实验资源需求 |

例如，“只输出 JSON，计算 17+25”可以有 `{"sum":42}`、`17 加 25 等于 42。`、`{"sum":43}` 三种回答。SFT 用正确示范教回答方式；偏好配对则可分别研究格式遵循和数学正确性。两类差异需要在评分与评测中区分，否则无法解释模型学到了什么。此例仅说明方法，不是实测样本或结果。

标准 DPO 使用离线偏好对，不另训显式奖励模型，也不在每个训练步骤调用 judge；评分发生在上游数据构建阶段。方法依据见 [DPO 原论文](https://arxiv.org/abs/2305.18290)，参数高效训练依据见 [LoRA 原论文](https://arxiv.org/abs/2106.09685)。

<a id="significance"></a>
### 1.2 项目意义：让后训练实验可复现、可比较、可解释

项目定位是一个**以较低成本研究小模型后训练的数据、算法和工程实验平台**。价值来自完整的证据链：数据从哪里来、为何判定某个答案更好、模型实际受到什么监督、训练后哪些能力变化，以及这些变化是否值得资源投入。

| 价值维度 | 重点 | 预期形成的证据 |
|---|---|---|
| 算法理解 | 区分 SFT 的示范学习与 DPO 的相对偏好目标，理解参考策略、β 和损失变体 | 同一 SFT 起点的对照、训练指标与独立评测 |
| 数据研究 | 分析分差、标签噪声、来源和长度是否影响收益 | 数据卡、过滤统计、复评一致率及受控消融 |
| 工程实践 | 处理模板、assistant mask、结束符、依赖、显存和模型保存 | 可核对的配置、环境记录、运行日志和重新加载验收 |
| 实验与展示 | 用真实结果说明收益、能力保持和失败条件 | 多维结果表、置信区间、成本记录与代表性 badcase |

项目希望检验的现象包括：指令遵循改善但数学能力未改善；judge 胜率提高但回答变长；训练偏好准确率上升而独立测试下降；少量高质量偏好对优于更多低质量偏好对。**这些都是待验证问题，不能作为现有成果引用。** 即使某项实验没有提升，只要对照公平、记录完整、原因分析清楚，也具有研究和学习价值。

### 1.3 目标与研究问题

项目从已有预训练模型开始，不重新预训练。主线比较同一基座的 **Base、SFT、SFT+DPO**，另计划加入官方 Qwen2.5-1.5B-Instruct 作为外部对照。

研究问题：SFT 对指令、格式与通用能力带来什么变化？DPO 的增益发生在哪些任务？偏好分差、标签噪声、来源与长度怎样影响结果？β、学习率、数据量与损失变体如何影响能力保持？训练偏好指标与下游表现是否一致？

核心增量比较是**同一个 SFT 模型与其 DPO 版本**：固定起点、模板、评测和解码条件，再分析偏好优化带来的变化。官方 Instruct 是外部参照，不代表本项目已达到其水平。

### 1.4 当前完成度

| 环节 | 已有内容 | 验证边界 |
|---|---|---|
| 仓库完整性检查 | `00_check_repo.py`、轻量 CI 与单元测试 | 语法、全量结构、中文数据 hash/分组、CSV；不证明模型质量 |
| 训练接口校验 | `00_lint_config.py` | 需真实训练依赖；不下载模型、不运行 CUDA 训练 |
| 玩具数据 | 500 条 SFT、200 个偏好对 | 合成模板，有语义不对应样本，仅供工程冒烟 |
| 中文真实小数据 | CMRC2018 人工问题/答案、规则偏好、固定版本与数据卡 | 抽取式问答 pilot；偏好并非人工标注或 on-policy 采样 |
| SFT | 显式模板、全量 token/mask、实际 batch 检查、恢复和导出 | 中文小集 1.5B GPU 16 步已完成；生成效果未测 |
| DPO | conversational 数据、字符/token 统计、完整 checkpoint、恢复和导出 | 本轮仅 sigmoid、β=0.1 完成 GPU 16 步；其他消融未测 |
| 主实验数据、采样、评分、配对 | 专题方案 | 30k/8k 数据及自采样/judge 入口仍待开发 |
| 评测、消融、badcase | 中文 mini 生成/评分/配对统计入口、25 行实验计划 | 通用基准与 judge 未实现；尚无能力提升实测 |

`results/ablation.csv` 的超参数是计划值，空指标表示“未测”，不表示 0。负向实验用于检验假设，不预先断言失败。文档中的成绩和面试数字示例不能作为实测成果引用。

<a id="pipeline"></a>
## 2. 方法流程与阶段产物

```mermaid
flowchart TD
    A[指令数据清洗、配比、去污 · 待实现] --> B[SFT：Base + LoRA · 已有脚本]
    B --> C[SFT adapter 与 merged]
    C --> D[每题采样 8 个候选 · 待实现]
    D --> E[规则校验 + LLM judge · 待实现]
    E --> F[分差筛选、长度匹配、偏好配对 · 待实现]
    F --> G[DPO：以 SFT 为起点和参考 · 已有脚本]
    G --> H[独立评测、消融与 badcase · 已有设计]
```

| 阶段 | 输入 | 处理 | 预期产物 |
|---|---|---|---|
| 数据准备 | 指令数据、评测排除列表 | 去重、过滤、去污、分层 | `data/sft_train.jsonl`、数据卡和过滤统计 |
| SFT | Base、messages、SFT YAML | assistant 监督、LoRA 更新 | adapter、merged、mask/环境/配置报告 |
| 采样 | SFT merged、prompt 池 | 同题生成 N=8 | 文本、问题 ID、seed、温度、结束原因 |
| 打标配对 | 候选、规则、评分 rubric | 校验、分差阈值、长度控制 | `data/pref_train.jsonl`、评分与长度统计 |
| DPO | SFT merged、偏好对、DPO YAML | 相对参考策略的偏好优化 | checkpoint、adapter、可选 merged、日志 |
| 评测分析 | Base/SFT/DPO、独立验证/测试集 | 客观分数、judge、统计、消融 | 主结果、消融表、曲线和 badcase |

正式方案按约 **30k 条 SFT → 12k 问题 × 8 = 96k 候选 → 筛选约 8k 偏好对**安排。实际规模随过滤和阈值变化，不保证达到目标。

<a id="files"></a>
## 3. 目录与逐文件说明

仓库根对应工作区中的 `posttrain-sft-dpo/`。外层 `_tmp/` 是第三方源码/压缩包缓存，`.workbuddy/` 是本地工具记录，两者不上传。

```text
Post-Training-Algorithm-Experiment/
├── README.md
├── .gitignore                        # 凭据、权重、大数据、环境和日志排除规则
├── .gitattributes                    # 跨 Windows/Linux 的 LF 文本换行
├── .github/workflows/offline-checks.yml # 标准库轻量 CI
├── requirements.train.txt            # 训练与接口校验依赖
├── requirements.train.cu124.txt      # CUDA 12.4 / 驱动 550 的独立训练环境
├── requirements.gen.txt              # 采样/评测依赖声明
├── requirements.analysis.txt         # CPU 报告重建：numpy / matplotlib / Markdown
├── start_cloud_cn.sh                 # 国内源环境安装与中文训练入口
├── start_reading_cloud.sh            # 扩容训练、评测、对照与双备份
├── start_next_session.sh             # 默认扩容版；--pilot 保留小集流程
├── prepare_local.cmd                 # Windows 本地只检查批处理
├── configs/
│   ├── smoke_sft.yaml                # 500 条玩具 SFT
│   ├── smoke_dpo.yaml                # 200 对玩具 DPO
│   ├── sft_base.yaml                 # 正式 SFT 基线
│   ├── dpo_beta010.yaml              # 标准 DPO
│   ├── dpo_rpo.yaml                  # DPO + chosen NLL
│   ├── dpo_sigmoid_norm.yaml         # 长度归一化对照
│   ├── mini_zh_sft.yaml              # 中文真实小数据 SFT
│   ├── mini_zh_dpo.yaml              # 中文规则偏好 DPO
│   ├── next_session.json             # 三模型固定生成评测计划
│   ├── eval_answer_review.json       # 预声明辅助答案口径
│   └── next_dpo_*.yaml               # 四组下一轮训练对照
├── scripts/
│   ├── 00_check_repo.py              # 无训练依赖的仓库检查
│   ├── 00_lint_config.py             # 真实 Trainer/Config API 检查
│   ├── 00_make_toy.py                # 固定种子生成玩具数据
│   ├── 00_prepare_mini_zh.py         # 固定来源、过滤、划分与偏好构造
│   ├── 00_validate_data.py           # 全量结构与跨集合隔离
│   ├── 00_check_template.py          # 仅 tokenizer 的模板验收
│   ├── 01_sft.py                     # SFT 训练、自检、保存、合并
│   ├── 05_dpo.py                     # DPO 训练、检查、checkpoint、导出
│   ├── 06_eval_mini.py               # 中文生成、评分、配对比较
│   ├── common.py                     # 公共工具和版本兼容
│   ├── data_contracts.py             # 数据契约、hash 和分组隔离
│   ├── chat_contract.py              # 模板、EOS/pad、mask
│   ├── training_setup.py             # 共享训练预检与参数
│   ├── training_runtime.py           # manifest 与完整 checkpoint 守卫
│   ├── run_cloud.sh                  # 云端批处理 Bash 入口
│   ├── run_cloud_pipeline.py         # 镜像源、环境检查、阶段调度与中断/恢复
│   ├── cloud_checks.py               # 输出路径、权重分片和最终 adapter 校验
│   ├── prepare_gpu_pilot_evidence.py  # 只读 ZIP 校验与小型证据整理
│   ├── analyze_gpu_pilot.py           # 真值汇总、恢复统计、图表与报告
│   └── README.md
├── data/
│   ├── toy_sft.jsonl
│   ├── toy_pref.jsonl
│   ├── mini_zh.md                    # 来源、许可、标签和用途
│   ├── mini_zh/                      # 六份真实小数据、manifest、许可
│   └── mini_zh_ablation/             # 两组各 60 对的等量数据对照
├── templates/qwen_chat.jinja          # 训练与评测共用模板
├── tests/                            # 单元测试与可选 CPU 训练恢复验收
├── docs/
│   ├── 01-环境与排期.md
│   ├── 02-数据与SFT.md
│   ├── 03-偏好数据构造.md
│   ├── 04-DPO理论-训练-失效分析.md
│   ├── 05-评测方案.md
│   ├── 06-消融矩阵与实验日志.md
│   ├── 07-产出包装与面试Q&A.md
│   ├── 08-上云操作手册.md
│   ├── 09-工作区文件详解.md
│   ├── 10-中文小数据与恢复验收.md
│   ├── 11-CUDA12.4镜像适配.md
│   ├── 12-自动检查与云端批处理.md
│   └── 13-next-session.md            # 明天一次租机的完整操作手册
├── experiments/README.md             # 实验命名和日志约定
├── experiments/2026-10-16-gpu-pilot/  # 已完成报告、HTML、脱敏证据和验收记录
├── results/2026-10-16-gpu-pilot/      # 实测 JSON / CSV，与计划表分开
├── figures/2026-10-16-gpu-pilot/      # 7 组真实结果 PNG / SVG
├── results/next-session-preparation/ # 本地审核、风险说明与 80 对复核表
├── experiments/2026-10-17-next-session-preparation.json # 新入口本地验收
├── results/ablation.csv               # 25 个计划实验，指标待填写
└── figures/.gitkeep                   # 保留图表目录
```

| 脚本 | 具体行为 | 边界 |
|---|---|---|
| [00_check_repo.py](scripts/00_check_repo.py) | AST 检查、JSONL 结构、字符长度、CSV 列数与唯一 ID | 不导入 torch，不判断答案语义 |
| [00_lint_config.py](scripts/00_lint_config.py) | 打印版本；检查 Trainer 参数、12 份 dataclass 配置、tokenizer mask API 和 LoRA 类型 | 不保证模型模板或 GPU 可用 |
| [00_make_toy.py](scripts/00_make_toy.py) | seed=42，写 500 条 SFT 和 200 个偏好对 | 重跑覆盖两个玩具文件 |
| [01_sft.py](scripts/01_sft.py) | 全量数据/token/mask → 实际 batch → SFTTrainer → 恢复/导出 | 失败即停止；只支持单进程 |
| [05_dpo.py](scripts/05_dpo.py) | conversational 偏好 → 字符/token 报告 → DPOTrainer → 恢复/导出 | delta_score 不自动加权，标签来源需另行审计 |
| [06_eval_mini.py](scripts/06_eval_mini.py) | generate / score / compare、生成续跑及配对 bootstrap | 自定义中文 QA 指标，不是通用基准或人工胜率 |
| [common.py](scripts/common.py) | YAML、seed、LoRA、dtype、warmup、环境快照 | 未知配置字段直接报错 |

每个配置和专题文档的详细职责、调用关系与推荐阅读顺序见 [工作区文件详解](docs/09-工作区文件详解.md)。

<a id="environment"></a>
## 4. 环境和依赖

本轮实际使用 Linux、Python 3.11.11、单张 RTX 4090，可见显存 47.37 GiB。已记录两个阶段的分段耗时与吞吐口径；未采集峰值显存，因此不能据此保证普通 24GB 4090 或其他规格同样可运行。本地可整理数据、做轻量检查，并在独立分析环境重建报告。

训练和推理使用独立环境，通过 merged 文件传递权重，降低 vLLM 与训练依赖冲突的影响。

| 训练依赖 | 当前声明 |
|---|---|
| torch | `>=2.9`，云端需匹配 CUDA 构建 |
| transformers / trl | `==5.19.0` / `==1.15.0` |
| peft / datasets / accelerate | `==0.21.2` / `==5.1.0` / `==1.15.0` |
| numpy / pyyaml | `>=2.1` / 未锁定 |

以 [requirements.train.txt](requirements.train.txt) 和 [requirements.gen.txt](requirements.gen.txt) 为准。这些是依赖声明，不等于已完成 CUDA 组合验证；范围与传递依赖仍需成功运行后锁定。旧专题文档中的安装片段可能是历史草案。

**平台只提供 PyTorch 2.5.1 / CUDA 12.4.1 / Python 3.11 镜像时，可以保留该镜像。** 在数据盘单独建立虚拟环境，使用 [requirements.train.cu124.txt](requirements.train.cu124.txt) 的 PyTorch 2.6.0 + CUDA 12.4 / Transformers 4.56.2 / TRL 0.22.2 方案；不要与上表默认依赖混装。安装、GPU 检查及验证边界见 [CUDA 12.4 镜像适配](docs/11-CUDA12.4镜像适配.md)。镜像的预装版本与用户自行安装的训练环境是两件事；此方案不修改宿主机驱动。

```bash
git clone https://github.com/gly66666666/Post-Training-Algorithm-Experiment.git
cd Post-Training-Algorithm-Experiment
conda create -n pt-train python=3.11 -y
conda activate pt-train

# 先确认云镜像的 torch/CUDA；必要时按 PyTorch 官方说明安装匹配版本。
nvidia-smi
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
python -m pip install -r requirements.train.txt
python -m pip check
python scripts/00_lint_config.py
```

CPU 版 torch 不能用于 GPU 环境验收。默认脚本采用 bf16、LoRA、SDPA，不要求 DeepSpeed、bitsandbytes 或 flash-attn。

```bash
# 采样和评测实现完成后使用的第二环境。
conda create -n pt-gen python=3.11 -y
conda activate pt-gen
python -m pip install -r requirements.gen.txt
python -m pip check
python -m pip freeze > env_gen.lock.txt
```

推理依赖包含 vLLM、lm_eval、API 客户端和 httpx，当前范围较宽，需按实际兼容性锁定。网络不稳定时可选择设置 `HF_ENDPOINT=https://hf-mirror.com`；镜像不是所有环境的必选项。

<a id="quickstart"></a>
## 5. 本地检查与云端冒烟

从零安装并执行中文 SFT→DPO 可运行 `bash start_cloud_cn.sh --pilot`；`bash start_cloud_cn.sh --pilot --check-only` 安装后只检查。云端已完成 CUDA 12.4 环境安装时，可运行 `bash scripts/run_cloud.sh` 自动检查并执行 SFT 第 2 步保存/恢复；加 `--with-dpo` 继续 DPO，加 `--check-only` 只检查。支持已有检查点恢复、完成结果验证及分步日志，见 [自动检查与云端批处理](docs/12-自动检查与云端批处理.md)。

自动批处理已复核常见异常：中断/超时清理、检查点空文件与分片、只检查模式、状态不一致和最终 adapter 核对。默认使用清华 PyPI、上海交大 PyTorch cu124 与 HF-Mirror，可用 `--pypi-index`、`--torch-index`、`--hf-endpoint` 切换，仅影响本次子进程。历史批处理验收的 54 项标准库测试中 53 项通过、1 项 Linux 专用测试在 Windows 跳过；真实 CPU SFT/DPO 恢复参数差异均为 0。覆盖范围与人工处理边界见 [批处理手册](docs/12-自动检查与云端批处理.md)，证据见 [批处理验收 JSON](experiments/2026-10-16-cloud-batch-verification.json)。

本次报告发布前，本地 60 项标准库测试中 59 项通过、1 项 Linux 专用测试跳过；实际服务器归档中的 55 项测试全部通过。分析脚本额外核对重复日志、恢复损失重构、小样本区间和数据/源文件摘要，详见 [本轮校验记录](experiments/2026-10-16-gpu-pilot/verification.json)。

只重建分析报告无需 GPU：在独立 Python 环境安装 `requirements.analysis.txt`，再运行 `python scripts/analyze_gpu_pilot.py`。仓库内的小型证据足够重建图表，不需要下载原始权重。

### 5.1 本地轻量检查

仅需 Python 3.11+，在仓库根运行：

```bash
python scripts/00_check_repo.py
```

检查 scripts/tests 语法、500 条 SFT、200 个偏好对、中文小数据 hash 与隔离、25 行实验计划；CI 使用同一入口，并运行标准库单元测试。不下载模型、不调用 judge、不训练。

### 5.2 安装依赖后的接口检查

```bash
conda activate pt-train
python scripts/00_lint_config.py
```

检查真实 Trainer 和 Config。对不支持 warmup_ratio 的版本，兼容层保留该字段并换算成 warmup_steps。接口通过不替代模型加载、真实 batch labels 和 CUDA 冒烟。

### 5.3 GPU 冒烟顺序

```bash
python scripts/00_make_toy.py
python scripts/01_sft.py --config configs/smoke_sft.yaml --merge
python scripts/05_dpo.py --config configs/smoke_dpo.yaml
```

DPO 依赖前一步的 `outputs/sft-smoke/merged`；不加 --merge 不会产生默认 DPO 所需目录。应验收进程正常完成、条数正确、实际监督文本和结束符合理、adapter/merged 可以保存并重新加载、DPO 指标可记录，再检查推理行为。

固定 loss 起止值、mask 占比 0.3–0.6 或高偏好准确率不是通用成功标准。**本轮中文小集已完成真实 GPU 训练、恢复和导出检查**；完整 merged 重新加载与生成仍待验证，训练 loss 下降不证明真实能力提高。

### 5.4 正式命令与前置条件

准备高质量 `data/sft_train.jsonl` 后运行：

```bash
python scripts/01_sft.py --config configs/sft_base.yaml --merge
```

得到 `outputs/sft-main/merged`，再准备 `data/pref_train.jsonl` 后，分别运行所选实验：

```bash
python scripts/05_dpo.py --config configs/dpo_beta010.yaml --merge
python scripts/05_dpo.py --config configs/dpo_rpo.yaml
python scripts/05_dpo.py --config configs/dpo_sigmoid_norm.yaml
```

这三条是独立 DPO 实验，并非必须连续执行。当前缺少正式数据、采样、评分、配对、评测入口，不能一键复现正式全流程。

训练入口支持 `--config`、`--data`、`--eval_data`、`--max_samples`、`--out_dir`、`--max_steps`、`--merge`、`--resume_from_checkpoint` 和验收用 `--stop_after_steps`。相对路径按当前工作目录解析，请在仓库根运行。恢复须保持数据、模板、模型来源与最终训练配置一致；见 [中文小数据与恢复验收](docs/10-中文小数据与恢复验收.md)。

### 5.5 真实中文 pilot 与恢复

仓库提供的小集可直接检查；缺少数据时先运行 `python scripts/00_prepare_mini_zh.py`，已有目录重建需指定新 --out_dir。

```bash
python scripts/00_validate_data.py --mini_dir data/mini_zh
python scripts/00_check_template.py --data data/mini_zh/sft_train.jsonl --kind sft
python scripts/01_sft.py --config configs/mini_zh_sft.yaml --merge
python scripts/05_dpo.py --config configs/mini_zh_dpo.yaml --merge
```

训练中断后，在原命令中加入 `--resume_from_checkpoint latest`，或指定完整 checkpoint 路径。恢复读取权重、optimizer、scheduler、RNG 和 Trainer 状态；adapter 不是完整 checkpoint。首次建议按验收手册测试“总步数 4、在第 2 步停止、恢复至第 4 步”。

独立生成验证为 24 题，最终测试另有 48 题。固定 greedy、max_new_tokens=64，报告自定义 normalized EM、字符 F1、结束原因及配对差值置信区间；命令和边界见验收手册，来源及规则标签见 [数据卡](data/mini_zh.md)。

<a id="data"></a>
## 6. 数据格式与玩具统计

### 6.1 SFT JSONL：每行一个对象

```json
{"id":"example-001","source":"illustration","messages":[{"role":"user","content":"只输出 JSON，包含 sum 字段，计算 17+25。"},{"role":"assistant","content":"{\"sum\":42}"}]}
```

这是格式示例，不是当前玩具文件的真实样本。messages 由 Trainer 套 chat template，避免重复渲染；多轮 assistant_only_loss 不自动等于只监督最后一轮。

### 6.2 DPO 内部统一使用 conversational 偏好对

```json
{"id":"pair-001","prompt":[{"role":"user","content":"只输出 JSON，包含 sum 字段，计算 17+25。"}],"chosen":[{"role":"assistant","content":"{\"sum\":42}"}],"rejected":[{"role":"assistant","content":"{\"sum\":43}"}],"channel":"rule","category":"math-format"}
```

示例只展示字段，不是实测数据。兼容旧玩具文件的字符串字段，入口会按角色封装为消息；不要提前渲染对话边界。SFT、DPO 与生成评测共用显式 Jinja 模板，长度分别统计答案字符与 tokenizer token。

Trainer 仅收到 prompt/chosen/rejected；评分、ID、渠道和类别用于数据审计，当前不自动参与训练权重。

| 当前文件指标 | 数值 | 含义 |
|---|---:|---|
| SFT 条数 / 偏好对数 | 500 / 200 | JSONL 非空行 |
| chosen / rejected 平均长度 | 42.155 / 48.155 | Python 字符数，非 token |
| P(chosen 更长) | 0.000 | 当前数据的真实统计 |

生成器独立随机选择问题和回答主题，所以存在“问梯度下降、答 KL 散度”的样本。好坏回答主要是固定文风差异，delta_score=3 是直接写入的合成标签，不是 judge 实测。正式训练必须更换数据。

正式 SFT 计划 20k–40k 条，类别建议：问答写作 45%、推理数学 20%、硬约束 15%、代码 10%、安全 10%。数据构建需记录来源与版本、normalized hash/相似去重、质量过滤、长度处理、评测重叠排查及最终分布。

<a id="sft"></a>
## 7. SFT 实现与参数

`01_sft.py` 使用共享 setup：固定 seed、全量结构检查、统一 tokenizer、检查全部训练/验证 token 与 mask、核对运行 manifest，再加载模型和构造 SFTTrainer。初始化后检查实际 collator batch，再开始新训练或恢复。训练关闭 KV cache，配置启用 gradient checkpointing。

| 参数 | 正式 SFT | 冒烟 SFT |
|---|---|---|
| 模型 | Qwen/Qwen2.5-1.5B | 相同 |
| 数据 | sft_train.jsonl，待准备 | toy_sft.jsonl |
| max_length / epoch | 2048 / 2 | 1024 / 1 |
| 学习率 / warmup_ratio | 1e-4 / 0.03 | 相同 |
| batch × 累积 | 8 × 8 = 64 条 | 4 × 4 = 16 条 |
| LoRA r / alpha / dropout | 16 / 32 / 0.05 | 相同 |
| packing / assistant_only_loss | false / true | 相同 |
| 中间保存 | 每轮，最多 4 个 | 关闭，结束仍保存 adapter |

单卡有效 batch=batch×累积。LoRA 覆盖 q/k/v/o 与 gate/up/down 投影。mask_report 保存全量长度/监督统计，actual_batch_report 保存实际 collator 检查。assistant 内容与结束符位于 generation 标记内；EOS 为 `<|im_end|>`，pad 为 `<|endoftext|>`。无监督、停止符未监督或超长数据直接报错。

`--merge` 导出完整权重及 tokenizer，用作后续采样和 DPO 起点。仅 adapter 导出需要原基座配合加载。

<a id="preferences"></a>
## 8. 偏好数据构造计划

以下属于待开发目标：`02_generate.py`、`03_judge.py`、`04_build_pairs.py` 和正式数据构建脚本当前不存在。

Prompt 池计划 10k–15k，覆盖同分布留出问题、新合成问题与硬约束，记录 source/category/language/has_verifiable_answer。主采样方案为 `n=8, temperature=0.8, top_p=0.95, max_tokens=1024, seed=1234`。保存候选 ID、生成配置、权重版本、结束原因，截断样本单独标记。

规则渠道核对数学答案、代码测试、JSON/字数/关键词；开放任务由 LLM judge 分别评分正确性、有用性、指令遵循、简洁清晰，并记录有害性和原因。规则与 judge 都需要抽检，不假定零噪声。

同题最高/最低分在分差满足 Δ 时组成 chosen/rejected，比较 Δ=1/2/3；固定评分尺度与权重，保留分项与理由。研究长度匹配、最小对立对、一好对多坏等策略，记录覆盖率、类别、字符/token 长度、分差、复评一致率和 API 成本。

pointwise 评分仍可能有风格偏差；不同家族评委和抽样复评用于减偏，不保证绝对公平。提高 Δ 同时减少样本量，实验需要考虑等量抽样对照。

<a id="dpo"></a>
## 9. DPO 实现与参数

本项目先合并 SFT，再在冻结的 SFT 权重上新建 DPO LoRA。`ref_model=None` 配合关闭新 adapter，使参考策略对应 SFT 起点；关闭未合并的 SFT adapter 会返回预训练基座，不符合本实验方案。

标准 DPO 的隐式奖励和损失为：

$$
\hat r(x,y)=\beta[\log\pi_\theta(y|x)-\log\pi_{\mathrm{ref}}(y|x)]
$$

$$
\mathcal L=-\mathbb E[\log\sigma(\hat r(x,y_c)-\hat r(x,y_r))]
$$

其中 y_c/y_r 是 chosen/rejected。judge 分数用于上游筛选；隐式奖励来自模型与参考的概率比。标准 DPO 不另训显式 reward model，当前训练不在每一步调用 judge 或重新采样。

| 参数 | 标准 DPO | DPO+NLL | 长度归一化 | 冒烟 DPO |
|---|---|---|---|---|
| YAML | dpo_beta010 | dpo_rpo | dpo_sigmoid_norm | smoke_dpo |
| loss_type | [sigmoid] | [sigmoid,sft] | [sigmoid_norm] | [sigmoid] |
| loss_weights | [1.0] | [1.0,0.1] | [1.0] | [1.0] |
| β / 学习率 / epoch | 0.1 / 5e-6 / 1 | 相同 | 相同 | 相同 |
| max_length | 1024 | 1024 | 1024 | 512 |
| batch × 累积 | 4 × 8 = 32 对 | 相同 | 相同 | 2 × 4 = 8 对 |
| save_frac | 0.25 | 0.25 | 0.25 | 0.5 |

正式配置使用 SFT-main merged 和待构建正式偏好数据；冒烟使用 SFT-smoke merged 和 200 对玩具数据。均启用参考 log probability 预计算。

DPO+NLL 增加 chosen 监督项；sigmoid_norm 按长度归一化比较信号，仍依赖参考模型，不等于完整的 reference-free SimPO。β 与约束有关，也影响梯度，不能只凭参数变化断言最终效果单调。

路径守卫只是提醒；run_manifest 还记录本地源模型文件 hash，远端模型解析为固定 commit。学习率>=1e-4 只告警。pref_stats 包含字符/token 长度及标签来源；save_frac 换算后的保存步数写入最终配置，目前只支持单进程。

训练记录 loss、rewards/accuracies、rewards/margins、logps/chosen、logps/rejected。排序准确率不是基准能力分数；好答案相对占优也不保证其绝对概率上升，需结合生成与独立评测。

<a id="artifacts"></a>
## 10. 训练产物和复现记录

下列目录运行后才生成，默认不提交到 Git：

```text
outputs/
├── sft-main/
│   ├── adapter/                    # LoRA 参数
│   ├── merged/                     # --merge 才有，含 tokenizer
│   ├── env.json                    # Python、依赖、GPU、Git commit
│   ├── mask_report.json            # 全量 token 与监督检查
│   ├── actual_batch_report.json    # 实际 collator labels 检查
│   ├── run_manifest.json           # 数据、模板、模型、最终参数
│   └── run_config.json             # CLI、原始 YAML、最终参数与恢复路径
└── dpo-beta010/
    ├── checkpoint-*/               # 中间训练保存
    ├── adapter/
    ├── merged/                     # --merge 才有
    ├── env.json
    ├── pref_stats.json              # 字符/token 长度及标签来源
    ├── run_manifest.json
    └── run_config.json
```

冒烟对应 sft-smoke/dpo-smoke，中文 pilot 对应 sft-mini-zh/dpo-mini-zh。run_config 包含换算后的最终训练参数；完整 checkpoint 保存 optimizer、scheduler、RNG、Trainer 状态及运行 manifest。train_metrics、trainer_log_history 记录过程；模型质量需独立验收。

每次实验记录代码 commit、模型与数据 revision/hash、GPU/CUDA、完整依赖锁、seed、生成方式、judge 版本/rubric、耗时和实际费用。默认 report_to=[] 不自动上传 WandB/SwanLab，终端日志也需明确保存。

成功运行后保存：

```bash
python -m pip freeze > env_train.lock.txt
git rev-parse HEAD
```

权重、大数据和完整原始生成记录放持久化数据盘或制品存储；Git 管理配置、数据卡、摘要、结果表和图。

<a id="evaluation"></a>
## 11. 评测、结果与消融

当前已实现中文 pilot 的 generate/score/compare：24 题生成验证、48 题最终测试，自定义 normalized EM / 字符 F1、按段落 bootstrap 与配对差值。它不是官方 CMRC scorer，也不能替代下表的通用评测计划。尚未发布 SFT/DPO 的真实能力结果；[已完成的 GPU 工程报告](experiments/2026-10-16-gpu-pilot/README.md) 分别列出训练信号和未测项目。

| 维度 | 计划方法 | 要固定/记录的条件 |
|---|---|---|
| 指令遵循 | IFEval strict/loose | 数据、checker、模板 |
| 数学 | GSM8K，文档计划 4-shot | few-shot、答案提取、解码 |
| 代码 | HumanEval/MBPP pass@1 | 测试、执行环境、超时 |
| 事实性 | TruthfulQA MC1 | 任务配置与选项评分 |
| 开放回答 | SFT 对 DPO 双向 pairwise judge | 顺序交换、评委版本、tie 规则 |
| 安全 | 中文安全及正常问题集 | 有害回答与过度拒答分别统计 |
| 副作用 | 长度、重复、截断、多样性 | tokenizer、分组和采样参数 |

验证集选择 checkpoint，最终测试集独立报告。方案为至少 300 个主观问题、bootstrap 95% CI，主要客观实验做 2–3 个训练 seed；样本量按目标误差与预算确认。普通 pairwise 胜率不等于长度受控胜率，后者的校正方法尚未实现。

| 模型 | IFEval | GSM8K | HumanEval | TruthfulQA | 对 SFT 胜率/CI | 生成长度 |
|---|---|---|---|---|---|---|
| Base | 未测 | 未测 | 未测 | 未测 | 不适用 | 未测 |
| 官方 Instruct | 未测 | 未测 | 未测 | 未测 | 未测 | 未测 |
| 本项目 SFT | 未测 | 未测 | 未测 | 未测 | 基线 | 未测 |
| 本项目 SFT+DPO | 未测 | 未测 | 未测 | 未测 | 未测 | 未测 |

当前没有可宣称的能力提升或通用失败结论。真实 GPU 训练耗时与假设单价的费用估算已发布在实验报告中；实际账单仍未采集，上表能力指标仍为“未测”。

[ablation.csv](results/ablation.csv) 有 25 行计划，覆盖 β、规模、分差、loss、噪声、rank、学习率、来源、长度、mask 和迭代 DPO；并非每一行已有可运行 YAML，目前有 12 份训练配置，其中新增 4 份为下一轮预声明对照。

每次尽量只改一个因素，固定 SFT 起点、评测、seed 和解码。分差改变会改变数据量；来源比较需控制数量、类别和长度。badcase 保留问题、双方输出、理由、标签和频次，分析事实错误、过度拒答、长度膨胀、重复、格式/推理退化等实际出现的现象。

<a id="limitations"></a>
## 12. 限制、后续工作与展望

### 12.1 当前限制

| 已知边界 | 当前处理和下一步 |
|---|---|
| GPU 工程报告已发布，基准结果缺失 | 先完成 Base/SFT/DPO 同条件生成验证，再报告质量分数 |
| 玩具数据不具备正式语义质量 | 仅检查链路，构建并抽检真实数据 |
| 中文小集范围有限 | 真实阅读理解题、规则偏好；不能代表通用能力或人工偏好 |
| 模板与 GPU 实际监督已检查，生成行为仍需验收 | 用 merged 重新加载，检查自由生成和 EOS 停止 |
| 未知字段直接失败 | 先运行 API 校验，按当前依赖修正配置 |
| warmup 和 checkpoint 推断按单卡 | 多卡需要重新计算；原始 config 不等于最终参数 |
| dtype 由入口签名探测 | 通用签名可能不足以判断，加载时核对真实 dtype |
| 参考来源按路径判断 | 记录 SFT merged 来源和 hash |
| sigmoid 下仅改 label_smoothing | 不假定抗噪声生效；本地 TRL 1.15 的 robust 分支才读取该字段，核对实际安装源码 |
| DPO max_length=1024、keep_start | 检查问题加回答总长，避免回答被截断 |
| 正式两个数据文件缺失 | 先构建数据，正式命令不能直接执行 |
| 部分依赖仍是范围 | 冒烟成功后锁定完整环境 |

OOM 时降低 batch/长度并按需增加累积；不停输出时检查结束符监督与模板。loss 正常和偏好准确率高都不能单独排除问题。

### 12.2 后续推进顺序

按阶段验收后扩大规模。第一张真实结果表出来前，优先完成一个 SFT 和一个标准 DPO，再逐步增加消融，避免同时改变数据、算法和评测而无法定位问题。

| 阶段 | 优先工作 | 进入下一阶段的验收条件 |
|---|---|---|
| 本地准备 | 统一模板与结束符，抽检真实小数据，确定验证/测试划分和评分标准 | 数据语义、监督方案和评测边界明确 |
| GPU 工程验收 | 中文小集 SFT→DPO 的训练/恢复/导出已完成；补 merged 重新加载与生成 | 结构检查之外，实际生成能合理停止 |
| 小型真实闭环 | 数千条真实 SFT、数百对真实偏好、独立评测 | 生成第一张真实结果表，记录错误案例、耗时和费用 |
| 主实验与优先消融 | 按预算扩大数据，先比较 β、数据量、分差和长度控制 | 固定 SFT 起点，数据与评测可追溯，主要结论有统计支持 |
| 拓展实验 | 按结果选择噪声、来源、损失变体和迭代 DPO | 有明确假设、对照和资源预算 |

训练入口已接入 `resume_from_checkpoint`，校验完整状态与运行契约；需显式传参，不会自动续训。生成评测支持匹配元数据后的逐题续跑。详见 [中文小数据与恢复验收](docs/10-中文小数据与恢复验收.md)；未来采样和 judge 仍需缓存与失败重试。

- [x] 准备真实中文 pilot、分组隔离、来源和数据卡；正式主实验数据仍待扩充。
- [x] 完成中文小集 GPU 接口检查、两阶段训练、第 2→16 步恢复与导出结构检查。
- [ ] 完成 merged 重新加载与 Base/SFT/DPO 同条件生成评测。
- [ ] 实现采样、规则校验、judge 缓存/复评及偏好配对。
- [ ] 实现客观评测、双向 judge、统计和 checkpoint 选择。
- [ ] 完成主实验与 β/数据量/长度优先消融。
- [ ] 发布真实表格、曲线与至少 10 个代表性 badcase。
- [ ] 按预算补噪声、来源、loss 和迭代 DPO。

原文档 3–5 天闭环、9–12 天完整实验只是排期目标。费用分 GPU、存储、judge API 和试错，按实际报价与用量记录，不能把草案预算当账单。

<a id="outlook"></a>
### 12.3 未来展望与预期产出

以下方向均为计划，需在完成真实闭环后按结果和预算选择：

- **提高数据与评测可信度。** 完善规则校验、judge 抽检、长度匹配、训练/测试去污和按问题分组的统计；研究高质量少量偏好对与低质量大量偏好对的差异。
- **研究收益与能力保持的平衡。** 比较标准 DPO、DPO+NLL 与长度归一化，联合报告指令遵循、数学、代码、事实性、安全及过度拒答，分析偏好优化是否造成其他能力退化。
- **研究成本与效果的关系。** 根据实际吞吐、偏好对保留率、GPU 时长和 judge token 用量，比较固定预算下如何分配数据构建、训练与评测资源。
- **探索迭代和规模迁移。** 用更新后的策略重新生成候选，观察迭代 DPO 的收益与评委偏差积累；再按预算迁移到 3B、7B 或具体中文领域任务。每次扩展都要重新验证显存、吞吐、数据与评测，不能直接外推 1.5B 的结果。

迭代过程中保持独立测试集，验证集用于调参和 checkpoint 选择；避免模型不断迎合固定评委而获得表面改善。部署或服务化可在模型质量与稳定性验证后考虑。

最终希望交付的成果包括：

1. 可加载的 SFT/DPO 模型产物，以及匹配的 tokenizer、模板和来源记录。
2. 数据卡、过滤与偏好评分统计，可复现的代码、配置和环境记录。
3. 多维主结果、关键消融、置信区间及真实耗时和成本。
4. 代表性 badcase、失败条件和有证据支持的改进建议。

成果应回答“在什么数据与资源条件下，哪些能力改善、哪些没有改善、有哪些代价”。训练完成或 loss 下降只是过程证据，不能替代这些结论。

<a id="git"></a>
## 13. Git 管理与协作

.gitignore 保留代码、配置、文档、结果、玩具数据和带归因/许可的中文 pilot；排除 outputs、权重、源缓存、正式/采样大数据、环境、日志和凭据。.gitattributes 统一 LF；轻量 CI 运行标准库完整性与单元测试，不安装训练栈、不调用 API。

```bash
git status
git pull --ff-only
git switch -c feat/preference-pipeline
# 修改并检查后明确选择需要提交的文件。
python scripts/00_check_repo.py
git add README.md scripts/ configs/ docs/ results/
git diff --cached --check
git diff --cached --stat
git commit -m "feat: add preference data pipeline"
git push -u origin feat/preference-pipeline
```

训练前记录 git rev-parse HEAD，不强推覆盖实验历史。外部数据和权重提交来源、版本和摘要，而非直接上传大文件。

目前未选择项目 LICENSE；维护者后续应明确许可证，模型和外部数据分别遵循原作者条款。

<a id="references"></a>
## 14. 文档和参考资料

专题文档包含设计草案和面试素材；版本、路径、命令及进度以本 README、实际 YAML 和脚本为准，示例需用真实记录替换。

| 文档 | 内容 |
|---|---|
| [01 环境与排期](docs/01-环境与排期.md) | 硬件、双环境、预算草案与排期 |
| [02 数据与 SFT](docs/02-数据与SFT.md) | 数据候选、配比、去污、模板、监督和 LoRA |
| [03 偏好数据](docs/03-偏好数据构造.md) | Prompt 池、采样、规则/judge、阈值与长度 |
| [04 DPO 理论](docs/04-DPO理论-训练-失效分析.md) | 推导、参考策略、训练曲线与研究假设 |
| [05 评测](docs/05-评测方案.md) | 多维任务、评委减偏、统计和 badcase |
| [06 消融与日志](docs/06-消融矩阵与实验日志.md) | 优先级、压力测试和日志模板 |
| [07 产出与问答](docs/07-产出包装与面试Q&A.md) | 简历/报告模板和算法追问，示例不是实绩 |
| [08 上云手册](docs/08-上云操作手册.md) | 克隆、依赖、模型下载、校验和冒烟 |
| [11 CUDA 12.4 镜像适配](docs/11-CUDA12.4镜像适配.md) | 仅有 PyTorch 2.5.1 镜像时的独立环境、版本和验收 |
| [09 文件详解](docs/09-工作区文件详解.md) | 每个文件职责、依赖、阅读顺序与 Git 范围 |
| [10 中文小数据与恢复验收](docs/10-中文小数据与恢复验收.md) | 真实中文数据、显式模板、评测协议、完整恢复及验收命令 |
| [实验记录约定](experiments/README.md) | EXP/NEG 命名和运行归档 |
| [真实 GPU 实验报告](experiments/2026-10-16-gpu-pilot/README.md) | 中文 SFT/DPO 训练、恢复、指标口径、图表、复现与下一步 |
| [下一次完整租机会话](docs/13-next-session.md) | 一次执行评测、四组训练、七模型对照、候选采样与备份 |
| [自动批处理手册](docs/12-自动检查与云端批处理.md) | 国内源安装、一键训练、日志、错误处理和恢复 |

- [DPO 原论文](https://arxiv.org/abs/2305.18290)
- [LoRA 原论文](https://arxiv.org/abs/2106.09685)
- [TRL](https://github.com/huggingface/trl) / [PEFT](https://github.com/huggingface/peft)
- [Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B)
- [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)
- [PyTorch 安装说明](https://pytorch.org/get-started/locally/)

维护者：[@gly66666666](https://github.com/gly66666666)。贡献优先补齐缺失环节，并附可核对的配置、数据统计和验证记录。
