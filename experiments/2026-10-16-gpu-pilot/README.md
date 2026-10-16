# Qwen2.5-1.5B 中文 SFT → DPO 单卡 GPU 实验报告

实验日期：2026-10-16；分析日期：2026-10-17。成功运行：`20261016-123948-2c9471`。时间线原始值为 UTC，正文中的北京时间为 UTC+8。

> 本轮已验证真实 1.5B 模型在单张 RTX 4090 上完成 SFT、DPO、第 2 步保存与恢复、模型导出及一致性检查。独立生成评测尚未执行，不能据此宣布中文能力、问答正确率或人工偏好胜率提升。

[TOC]

## 1. 主要结论与证据边界

1. **工程链路完成。** 两阶段均从第 2 步恢复到第 16 步、完成一轮数据遍历，最终导出通过检查；服务器实际运行 55 项标准库测试并全部通过。
2. **SFT 出现学习信号。** 训练步损失整体低于前几步；验证 loss 从第 8 步的 2.810315 降到第 16 步的 2.694479。但同一验证集的教师强制 token 准确率从 75.25% 降到 71.78%，两者并不等价，也都不是自由生成问答准确率。
3. **DPO 收益尚未确证。** 验证排序准确率依次为 9/16、7/16、11/16、9/16；最终仍为 56.25%，不确定性很大。验证 margin 约 0.003，log-prob 变化很小，表现为相对参考策略的弱更新。
4. **恢复会影响汇总指标口径。** 框架恢复后记录的 SFT/DPO `train_loss` 为 1.152673/0.606445；补齐前两步、按步骤等权重构后分别为 1.479960/0.692996。不能拿 0.606445 与 `ln(2)` 直接比较来宣布 DPO 已显著收敛。
5. **小实验的时间成本主要在准备。** 成功流程 1184 秒；四次 `Trainer.train` 累计 54.3273 秒，仅占 4.59%。该计时还包括评估和训练内部保存，并非纯 GPU 核函数计算时间。
6. **备份完整。** 283 个 ZIP 成员通过全量 CRC，备份清单的文件名/大小一致；两个最终 adapter 与各自 checkpoint-16 的完整文件 SHA256 一致。

| 阶段 | 优化器步数 | 框架原始 train_loss | 重构全程步均值 | 最终验证 loss | 两段 Trainer 计时/秒 |
|---|---|---|---|---|---|
| SFT | 16 | 1.152673 | 1.479960 | 2.694479 | 28.1067 |
| DPO | 16 | 0.606445 | 0.692996 | 0.691659 | 26.2206 |

重构值是按优化器步骤计的平均损失，不是全语料按监督 token 加权的 NLL。不同阶段的 SFT 交叉熵与 DPO 偏好目标不能直接横向比较数值高低。

## 2. 背景、意义与本次研究问题

预训练目标提供语言与知识基础，实际应用还需要模型按任务要求组织回答。SFT 用正确示范学习中文阅读理解的回答方式；DPO 用同一问题下的 chosen/rejected 对调整相对于参考模型的回答偏好。DPO 在离线偏好对上优化分类式目标，无需在每个更新步骤现场调用 judge 或训练独立奖励模型，方法依据见 [DPO 原论文](https://arxiv.org/abs/2305.18290)。

本项目用 LoRA 冻结基座、仅训练低秩增量，降低可训练参数规模；两阶段各有 18,464,768 个适配器参数，约为 1,543,714,304 个基座参数的 1.196%。该比例来自本次安全张量头的形状统计，而非宣传规格。[LoRA 原论文](https://arxiv.org/abs/2106.09685)

本轮首先回答工程问题：在平台只提供旧预装镜像时，能否用独立 CUDA 12.4 环境，正确处理中文数据和模板，完成可恢复训练并保存可追溯结果？其次观察小样本学习信号。它不是 3 万条 SFT / 8 千对偏好的主实验，也没有提供通用对齐能力的验证。

## 3. 证据来源与完整性

- 原备份：`posttrain-fast-20261016-131841-f73793.zip`，大小 8,052,831,018 字节，约 7.500 GiB；未修改、删除或重命名原下载。
- 下载最初是预分配的 `.oss.temp`，虽然大小已达到目标值，ZIP 中央目录尚不可读。正式文件稳定后确认两次观察间隔超过一分钟，并在排除并发写入的只读句柄下校验。
- 全部 283 个成员完成 CRC 读取，未压缩载荷 8,052,777,714 字节；`BACKUP_MANIFEST.json` 中文件集合与大小通过核对。
- [归档校验凭据](evidence/archive_receipt.json)、[完整成员清单](evidence/archive_inventory.json)、[云端源文件 SHA256](evidence/source_hashes.json) 和 [权重头统计](evidence/weight_headers.json) 随报告公开。原始权重和压缩包不上传 Git。
- 分析直接读取 JSON、日志和 safetensors 结构；没有执行备份中的脚本，也没有反序列化 optimizer/RNG 的 pickle 文件。CRC 检查支持成员数据与归档内校验值一致，清单核对文件集合及大小；两者不认证上传源的身份，也不等于完整模型重新加载与生成验收。
- 已核对 41 个训练关键源码、配置、模板、数据和依赖文件，当前工作区不匹配数为 0。README 和报告是运行后补充，服务器记录的 `git_commit=unknown` 仍是追溯缺口；不能把后来发布的提交号倒填为当时已记录的版本。

## 4. 实测硬件与软件环境

平台预装镜像是 PyTorch 2.5.1 / CUDA 12.4.1 / Python 3.11；实际训练使用项目 `.venv-cu124` 中的另一套依赖。预检记录 `cuda_available=true`、CUDA runtime 12.4、RTX 4090，可见显存 47.37 GiB，小型 BF16 反向传播通过。GPU 名称字符串没有标出扩显存版本，显存容量以预检数值为准。

| 组件 | 实测版本 |
|---|---|
| Python | 3.11.11 |
| torch | 2.6.0+cu124 |
| transformers | 4.56.2 |
| trl | 0.22.2 |
| peft | 0.17.1 |
| datasets | 3.6.0 |
| accelerate | 1.10.1 |
| numpy | 2.2.6 |
| pyyaml | 6.0.2 |
| huggingface-hub | 0.35.3 |
| tokenizers | 0.22.1 |
| safetensors | 0.6.2 |

Linux 内核为 `5.15.0-177-generic`，glibc 2.35。归档没有宿主驱动、CPU/内存分配、GPU 峰值显存、利用率和功率采样，所以这些字段保持“未采集”，不能从选购截图推算训练时实际资源占用。

普通 Python 包走清华源，精确的 `torch==2.6.0+cu124` 走交大源，模型/tokenizer 走 HF-Mirror。镜像改变下载位置，不改变应固定的版本和模型提交。

## 5. 数据构成、偏好信号与隔离

| 文件 | 记录数 | 独立段落数 | 用途 |
|---|---|---|---|
| pref_train.jsonl | 64 | 64 | preference |
| sft_train.jsonl | 128 | 128 | sft |
| pref_validation.jsonl | 16 | 16 | preference |
| sft_validation.jsonl | 16 | 16 | sft |
| eval_validation.jsonl | 24 | 24 | eval |
| eval_test.jsonl | 48 | 48 | eval |

六份数据共 296 条记录，偏好数据按“对”计。SFT 训练与偏好训练分别来自 CMRC2018 原始 train；各验证集和 48 题最终测试集来自公开 dev 的互斥段落组。这里的 `eval_test` 是项目自己隔离的最终测试集，**不是官方隐藏测试集**。源版本固定为 `c0eb1b6ba219847457e6af3180da722bbeb656af`，来源和 CC BY-SA 4.0 许可保存在数据卡与 `DATA_LICENSE.txt` 中。[CMRC2018 固定版本](https://github.com/ymcui/cmrc2018/tree/c0eb1b6ba219847457e6af3180da722bbeb656af)

SFT 使用中文材料、问题与原人工答案；DPO 的 chosen 是当前问题的原答案，rejected 是同段落中另一问题的答案，经过重合等过滤。64 对全部标为 `rule_constructed`。这些标签表示“依据原 QA 构造的答案交换”，不能改称人工偏好标注，也不是当前模型在线采样再评审得到的数据。

本次重新核对六份文件 SHA256、行数和段落组交集，没有发现跨集合的规范化段落重叠。此检查不能保证语义近重复完全消失，也不能排除预训练数据污染。正式研究前还需人工复核答案边界、多答案别名、过长答案和负例是否真的错误。

64 对训练回答的 chosen/rejected 平均长度分别为 13.015625/13.625 字符、9.359375/10.015625 token；chosen 更长的比例分别为 31.25%/39.0625%。差异不大但方向固定，应继续做长度分桶和长度匹配对照。回答 log-prob 总和受长度影响，不能把 chosen 的 log-prob 更高直接当作任务正确率。

![数据构成与回答长度](../../figures/2026-10-16-gpu-pilot/data_composition.png)

## 6. 模型、目标函数、模板与超参数

SFT 起点为 `Qwen/Qwen2.5-1.5B`，模型提交固定到 `8faed761d45a263340a0528343f099c05c9a4323`。DPO 起点是本轮 `outputs/sft-mini-zh/merged`，其本地配置、tokenizer 与模型文件指纹进入运行契约；两阶段都用 BF16、SDPA、LoRA `r=16, alpha=32, dropout=0.05`，目标模块为 q/k/v/o 与 gate/up/down 投影。

| 参数 | SFT | DPO |
|---|---|---|
| per_device_train_batch_size | 2 | 1 |
| gradient_accumulation_steps | 4 | 4 |
| learning_rate | 0.0001 | 5e-06 |
| num_train_epochs | 1 | 1 |
| warmup_ratio | 0.03 | 0.1 |
| gradient_checkpointing | True | True |

SFT 有效批量为 `2 × 4 × 1 GPU = 8`，128 条数据对应 16 次更新。DPO 有效批量为 `1 × 4 = 4`，64 对同样对应 16 次更新。SFT 学习率峰值 1e-4、热身比例 0.03；DPO 峰值 5e-6、热身比例 0.1。图中的学习率是日志记录值，不把第 16 步日志的小正值误称为调度器最终状态未归零。

SFT 只监督 assistant 内容与结束符，packing 关闭；共享 `templates/qwen_chat.jinja`，EOS 为 `<|im_end|>`，pad 为 `<|endoftext|>`。最大序列长度 1536，本次所有数据实际最长不超过 632 token，未发生截断。实际 SFT collator 检查了 2 条、36 个监督 token；预处理验收另覆盖全部 128 条。

DPO 使用 sigmoid loss、β=0.1、固定参考策略并预计算参考 log-prob。其目标可写为 `-log sigmoid(β[(logπθ(y+|x)-logπref(y+|x))-(logπθ(y-|x)-logπref(y-|x))])`。相对策略与参考策略相同时，对应 `ln(2)≈0.693147`。本轮保留完整 prompt，旧版 TRL 的 `max_prompt_length` 设置为 None；实际训练 prompt 最长 570、验证最长 559，额外 EOS 和截断计数均为 0。配置里仍有 `truncation_mode=keep_start`，但本次 token 预检未允许其悄悄裁剪输入。

## 7. 执行过程与断点恢复

成功流程从北京时间 **20:39:48 到 20:59:32**，21 个子进程全部通过。两个阶段均先到第 2 步完整保存，再经活动配置校验恢复到第 16 步。

- SFT 归档保留 checkpoint-2、8、16。
- DPO 归档保留 checkpoint-4、8、12、16；checkpoint-2 曾用于恢复，随后因 `save_total_limit=4` 正常轮转移除。缺少它不等于没执行恢复，恢复路径和成功日志仍在运行记录中。
- 完整恢复需要权重、optimizer、scheduler、RNG、Trainer 状态及运行 manifest；只保存 adapter 不能代替完整检查点。
- 最终检查点的状态是 `global_step=max_steps=16, epoch=1.0`。本地完整 CRC 通过，关键文件非空；本轮实际从第 2 步恢复成功，但没有对最终 checkpoint-16 再做一次优化器更新，也没有证明其所有 pickle 内容都经独立语义检查。
- 逐步历史覆盖 1–16，训练记录与同一步验证记录分开处理；精确重复可以去重，冲突记录会让分析脚本拒绝继续，不用后一次曲线覆盖前一次来掩盖问题。

本地追加了权重证据：两个导出 adapter 都与最终 checkpoint-16 的完整文件逐字节相同。SFT 的 checkpoint-2→16、DPO 的 checkpoint-4→16 都有 392/392 个 LoRA 张量变化；相对 L2 变化约 4.057%/0.1744%。这证明参数确有更新，不证明更新改善能力，也不等同“连续训练与恢复训练参数完全一致”的对照实验。

| 最终 adapter | SHA256（与对应 checkpoint-16 一致） |
|---|---|
| SFT | `6c8707ce8848dd26928b6bf6dd4970d41760ef866661b09cf9df48f612b51849` |
| DPO | `074261b4f2724eac319f8f76ea772800a41d3c41f3c7bfe157a919189d46640c` |

此前 CPU 微型随机模型的连续/恢复参数差异为 0，是另一项测试；本次 GPU 没有单独的连续训练对照，不能移用该结论。

## 8. 训练曲线与 SFT 结果

![训练诊断](../../figures/2026-10-16-gpu-pilot/training_diagnostics.png)

SFT 步损失从前几步的 2.3153、2.9213、2.7643，进入较低但有明显批次波动的区间，末步为 0.9694。不同步骤处理不同样本，不能把首末两个 batch 的差直接解释成固定测试集提升。全 16 步重构均值为 1.479960，梯度范数最大约 17.33，未发现非有限值。

SFT 验证 loss 从 2.810315 到 2.694479，下降约 4.12%；教师强制 token 准确率从 75.2518% 到 71.7796%，下降约 3.47 个百分点。交叉熵还关心给正确 token 的概率大小，argmax 准确率只关心最高概率 token 是否正确，因此方向可以不同。验证仅 16 条、两次测量，没有基座的同条件评测，尚不足以判断稳定泛化收益或确诊过拟合。

恢复后 SFT `num_tokens` 从第 2 步的 5695 重新开始累计，第 3 步为 2671，第 16 步为 42050；两段相加为 47745 token。不能将计数器复位理解为少训练了数据。Trainer 状态中的 `num_input_tokens_seen=0` 也不能解释为没有输入，相关默认计数器没有启用。

## 9. DPO 验证与不确定性

![验证指标与区间](../../figures/2026-10-16-gpu-pilot/validation_metrics.png)

| 步数 | DPO 验证 loss | 正确相对排序 | 准确率 | Wilson 95% 区间 | 奖励 margin |
|---|---|---|---|---|---|
| 4 | 0.691699 | 9/16 | 56.25% | 33.2%–76.9% | 0.002954 |
| 8 | 0.691745 | 7/16 | 43.75% | 23.1%–66.8% | 0.002876 |
| 12 | 0.690302 | 11/16 | 68.75% | 44.4%–85.8% | 0.005807 |
| 16 | 0.691659 | 9/16 | 56.25% | 33.2%–76.9% | 0.003054 |

这里的准确率判断的是 chosen 的**相对参考策略奖励**是否高于 rejected；不是中文阅读理解 EM，也不是人类偏好胜率。指标定义参见 [TRL 0.22.2 DPO 文档](https://huggingface.co/docs/trl/v0.22.2/dpo_trainer)。每对数据对应 6.25 个百分点，单个样本即可明显改变曲线。

第 12 步达到 11/16，但其 Wilson 95% 区间仍包含 50%；最后回到 9/16，最终区间约 33%–77%。这些是逐检查点的描述性二项区间，未校正多次查看，也不是对 checkpoint 间差异的配对显著性检验。没有逐题奖励表时，不能计算可靠的配对差值区间。不能事后挑第 12 步，再把同一验证集当作未看过的测试集。

![DPO 奖励与 log-prob](../../figures/2026-10-16-gpu-pilot/dpo_signals.png)

DPO 验证 loss 约 0.6903–0.6917，接近 `ln(2)`；第 4 与第 16 步只有约 0.00004 的差异。训练奖励 margin 正负交替，验证 margin 为 0.0029–0.0058；最终 chosen/rejected 平均 log-prob 约 -13.09/-27.09，随训练变化很小。结合 LoRA 参数变化，这更支持“发生了较小的策略更新”，尚不支持“偏好优化明显改善了回答”。学习率偏小、更新步数少、数据构造和已有模型先验均可能影响信号，需要受控实验，不能仅凭本次记录选定原因。

DPO 在第 15 步有一次梯度范数约 11.11 的尖峰，其他步骤多在 2–4 附近，无 NaN/Inf。参考 log-prob 预计算时出现 `requires_grad` 警告；后续策略梯度范数非零且适配器确有变化，不支持“整次 DPO 没有梯度”的解释。正式扩展前应记录参考前向与策略反向阶段、可训练参数清单和梯度监控。

## 10. 恢复后的 loss 与吞吐口径审计

![恢复指标口径](../../figures/2026-10-16-gpu-pilot/resume_metric_accounting.png)

本次使用的 [Transformers 4.56.2 Trainer 实现](https://github.com/huggingface/transformers/blob/v4.56.2/src/transformers/trainer.py) 在训练调用中重新初始化损失累计量，而结束时用绝对 `global_step` 作分母。恢复段只新增 14 步损失，终点步数为 16，因此原始汇总 `train_loss` 不能直接当作完整一轮均值。

分析保留原始 JSON，额外计算：`恢复段均值 = 恢复调用 train_loss × 16 / 14`；`全程步均值 = (前段 train_loss × 2 + 恢复调用 train_loss × 16) / 16`。因此 SFT 恢复段为 1.317340、全程为 1.479960；DPO 恢复段为 0.693080、全程为 0.692996。与 16 条四舍五入的逐步日志均值接近，微小差异来自日志精度。

框架吞吐同样不能直接照抄：首次只跑 2 步时，输出仍以完整数据量和计划 16 步作分子；恢复调用的分子也不是剩余样本数。本报告用完整一轮 128 条/64 对除以两段 Trainer 计时，得到约 **4.554 条 SFT/秒、2.441 对 DPO/秒**。它仍包含评估和内部保存，排除了调用前后的下载、加载和导出，不是纯训练 kernel 性能基准。

建议后续增加按阶段与恢复段记录的 `processed_examples`、`executed_optimizer_steps`、监督 token 数及分阶段计时，保留框架原始字段并另外发布口径清晰的派生指标。

## 11. 时间、资源、费用与备份体积

![时间构成](../../figures/2026-10-16-gpu-pilot/runtime_breakdown.png)

| 成功流程步骤 | 墙钟秒数 | 状态 |
|---|---|---|
| create-venv | 0 | passed |
| bootstrap-pip | 2 | passed |
| install-torch-cu124 | 419 | passed |
| install-profile | 65 | passed |
| repository | 0 | passed |
| offline-tests | 2 | passed |
| dependencies | 0 | passed |
| pipeline-layout | 0 | passed |
| cuda-and-versions | 7 | passed |
| data | 0 | passed |
| config-api | 6 | passed |
| trainer-preparation | 59 | passed |
| environment-lock | 0 | passed |
| sft-stop-at-2 | 475 | passed |
| sft-validate-checkpoint | 7 | passed |
| sft-resume-and-merge | 42 | passed |
| sft-verify-export | 4 | passed |
| dpo-stop-at-2 | 29 | passed |
| dpo-validate-checkpoint | 8 | passed |
| dpo-resume-and-merge | 55 | passed |
| dpo-verify-export | 4 | passed |

环境安装合计 486 秒；训练前检查约 74 秒；SFT 首段 475 秒，其中包括首次模型下载、加载、预处理和保存，内部 Trainer 仅 5.5496 秒。日志不足以把下载、加载等每项精确拆开，所以不能把其余时间全部算成下载。SFT 恢复及导出 42 秒，DPO 两段子进程分别 29/55 秒，恢复/导出校验合计 23 秒。

成功流程共 1184 秒，四次 Trainer 计时合计 54.3273 秒。归档还记录了两次官方 torch 下载被中断，以及一次并发任务被锁拒绝。最早记录到成功结束的观察窗口为 3102 秒，包含重试和间隔；没有最初租机时刻、最终关机时刻与账单，不能把它当作完整租用时长。

若仅作演示性估算，假设始终按 3 元/小时：成功窗口约 **0.987 元**，上述完整观察窗口约 **2.585 元**。两者都不是实际账单，未包含窗口外运行、后续打包上传、存储等费用；不把两次运行时间重叠相加重复计费。

| 类别 | GiB | 占未压缩载荷 |
|---|---|---|
| 其他状态、数据与代码 | 0.164 | 2.19% |
| LoRA 权重（含检查点） | 0.620 | 8.26% |
| optimizer 状态 | 0.965 | 12.87% |
| merged 完整模型 | 5.751 | 76.68% |

![体积与序列长度](../../figures/2026-10-16-gpu-pilot/storage_and_tokens.png)

两个 merged 安全权重各 3,087,467,144 字节；一个 adapter 权重为 73,911,112 字节，F32，共 392 个张量。merged 是 BF16，共 338 个张量、1,543,714,304 个参数。大部分备份体积来自两份完整模型及恢复状态，代码和图表很小。

SFT adapter 依赖原始基座；**DPO adapter 依赖本轮 SFT merged**，不能直接把它挂到原始 Base 就认为得到同一个模型。DPO merged 已包含两阶段结果。只保留 adapter 的轻量包适合应急传输，但不能替代完整恢复包。

## 12. 已测、未测与当前不能下的结论

| 项目 | 当前证据 |
|---|---|
| CUDA/BF16 与真实单卡训练 | 预检及两个阶段实际运行通过 |
| 中文数据、共享模板与实际监督 | 全量结构/hash/隔离、token 报告、实际 collator 与 DPO tokens 检查通过 |
| 第 2 步恢复到第 16 步 | 真实执行，状态、日志、最终导出相互支持 |
| 最终 adapter 与检查点一致 | 云端逐张量检查 + 本地文件 SHA256/字节一致 |
| merged 完整加载和生成 | 未测；现有检查为结构、tokenizer 与 EOS/pad |
| GPU 连续训练与恢复等价性 | 未做独立对照 |
| 24 题生成验证 / 48 题最终测试 EM、字符 F1 | 没有预测文件，未测 |
| Base / SFT / DPO 生成对比 | 未测 |
| 人工偏好胜率、LLM judge、通用基准 | 未测 |
| 峰值显存、利用率、功率、实际账单 | 未采集 |

不能宣称“DPO 提升中文问答质量”“已通过官方 CMRC 测试”或“达到主实验效果”。本轮最扎实的成果是工程链路和追溯记录；DPO 的学习效果仍是待验证问题。

## 13. 复现与下一次评测命令

仅重建报告和图，不需要 GPU、模型或原始 7.5 GiB 备份：

```bash
python -m pip install -r requirements.analysis.txt
python scripts/analyze_gpu_pilot.py
python -m unittest discover -s tests -p 'test_*.py' -v
```

从原始备份重新整理证据时，先确认下载结束，再执行；此步骤会读取全部 ZIP 数据做 CRC：

```bash
python scripts/prepare_gpu_pilot_evidence.py /path/to/posttrain-fast.zip --output experiments/2026-10-16-gpu-pilot/evidence
python scripts/analyze_gpu_pilot.py
```

原 GPU 训练复现使用 Linux 数据盘、固定 cu124 依赖和本仓库 mini 配置；新目录执行 `bash start_cloud_cn.sh`。已有结果需要保持运行契约一致后恢复，不在旧输出目录改变数据、学习率或总步数。

下一次 GPU 会话先补生成验证，固定 greedy、相同模板和 `max_new_tokens=64`，Base 使用上述固定提交：

```bash
PY=.venv-cu124/bin/python
$PY scripts/06_eval_mini.py generate --model Qwen/Qwen2.5-1.5B --revision 8faed761d45a263340a0528343f099c05c9a4323 --data data/mini_zh/eval_validation.jsonl --output outputs/eval/base-val.jsonl
$PY scripts/06_eval_mini.py generate --model outputs/sft-mini-zh/merged --data data/mini_zh/eval_validation.jsonl --output outputs/eval/sft-val.jsonl
$PY scripts/06_eval_mini.py generate --model outputs/dpo-mini-zh/merged --data data/mini_zh/eval_validation.jsonl --output outputs/eval/dpo-val.jsonl
$PY scripts/06_eval_mini.py score --data data/mini_zh/eval_validation.jsonl --predictions outputs/eval/base-val.jsonl --output outputs/eval/base-val-scores.json
$PY scripts/06_eval_mini.py score --data data/mini_zh/eval_validation.jsonl --predictions outputs/eval/sft-val.jsonl --output outputs/eval/sft-val-scores.json
$PY scripts/06_eval_mini.py score --data data/mini_zh/eval_validation.jsonl --predictions outputs/eval/dpo-val.jsonl --output outputs/eval/dpo-val-scores.json
$PY scripts/06_eval_mini.py compare --data data/mini_zh/eval_validation.jsonl --left outputs/eval/base-val.jsonl --right outputs/eval/sft-val.jsonl --output outputs/eval/base-vs-sft-val.json
$PY scripts/06_eval_mini.py compare --data data/mini_zh/eval_validation.jsonl --left outputs/eval/sft-val.jsonl --right outputs/eval/dpo-val.jsonl --output outputs/eval/sft-vs-dpo-val.json
```

本报告没有运行以上生成和评分命令。`compare` 的差值方向是 right−left，按段落组 bootstrap。先人工检查 24 题预测、答案别名与结束原因，再用 `compare` 做段落组配对 bootstrap。确认方案后对 48 题 `eval_test` 只做最终比较，不用它反复调参。项目 scorer 是自定义 normalized EM/字符 F1，与官方 CMRC 指标口径不同。

## 14. 下一步优先级与租机安排

| 优先级 | 工作 | 完成标准 |
|---|---|---|
| P0 | 备份完整包和报告、核对云端副本后关机 | 本地 CRC 通过；云端可见同名完整备份；控制台确认关机 |
| P1 | Base/SFT/DPO 的 24 题同条件生成验证 | 三份完整预测、评分、逐题 badcase 与分组置信区间 |
| P1 | 修正指标记录口径和追溯缺口 | 新增实际处理样本/步数、恢复段计时；训练前保存 git SHA 与源码清单 |
| P2 | 审核/扩充偏好数据，做长度匹配负例和少量人工复核 | 来源、标签理由、答案别名、段落隔离和错误类型清楚 |
| P2 | 从同一 SFT 起点做少量受控 DPO 对照 | 固定评测；逐次只改 β、学习率或训练步数之一，保留未提升结果 |
| P3 | 更多随机种子、最终测试和能力保持 | 不挑最佳种子；报告均值、区间、计算与存储成本 |
| P3 | 再考虑主实验自采样、judge 与通用基准 | 先完成可靠小集闭环，数据许可与评测成本可解释 |

以后租机前，在本地完成数据审核、配置与轻量测试，准备好固定版本依赖和下载源。开机后立即确认实际 GPU/显存、驱动兼容、数据盘空间和网络；先跑检查，再训练和评测。当前 47.37 GiB 可见显存已证明能完成这次小集，但没有峰值采样，不能据此承诺另一种显存容量也一定可用。下一次增加峰值显存和阶段利用率采样后，再比较租机规格。

模型缓存、环境和输出留在 `/hy-tmp` 数据盘，预算同时包含环境安装、首次下载、检查、导出与备份时间。备份时可用带进度的 ZIP_STORED 避免 gzip 压缩等待，但文件更大，上传仍受网络限制；下载后做全量 CRC。完整恢复需要保存检查点状态及 DPO 的 SFT 起点。平台规则及价格需在租用时重新核对，`/hy-tmp` 不当长期存储。[恒源云存储规则](https://gpushare.com/docs/data/storage/)、[计费规则](https://gpushare.com/docs/product/price/)

## 15. 交付文件与分析限制

- [发布前校验记录](verification.json) 与 [本地分析环境版本](analysis-environment.txt)：注明本地 60 项测试的通过/跳过范围、图表/链接检查和未测项目。
- `evidence/`：归档回执、环境、训练记录、检查点清单、运行时间线、权重与来源凭据。
- `report.html`：图表已内嵌，可离线打开；GitHub 中可下载后用浏览器查看。
- `../../figures/2026-10-16-gpu-pilot/`：7 组 PNG/SVG 图。
- `../../results/2026-10-16-gpu-pilot/`：完整机器可读 summary、训练/验证/时间/数据/存储 CSV。
- `../../scripts/prepare_gpu_pilot_evidence.py` 与 `../../scripts/analyze_gpu_pilot.py`：只读导入及报告重建。

本报告针对一次小样本、单种子、单张 GPU 的工程实验。推断与建议没有替代未执行的测试，已有检查没有覆盖完整 merged 推理、所有序列化状态的语义有效性或生产长期稳定性。后续研究应首先补齐公平的生成评测，再决定是否扩大训练规模。
