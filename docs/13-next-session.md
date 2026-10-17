# 明天一次租机：评测、训练、对照与备份

> 本页保留旧 mini 流程。当前扩容版使用 [CMRC + DRCD 操作说明](14-reading-cloud.md)，默认入口已切换；执行本页旧流程需加 `--pilot`。

更新：2026-10-17。本页是可执行的下一次会话方案；新增四组真实 GPU 训练和真实生成分数尚未执行。已有实验见 [真实 GPU 报告](../experiments/2026-10-16-gpu-pilot/README.md)。

## 1. 明早先看什么

本地已完成数据来源核验、风险审阅、等量数据对照、预先声明的辅助答案口径、整套服务器批处理及微型 CPU 工程验证。真实 1.5B 推理留给服务器：本机没有 CUDA，可用内存约 2.8 GiB，不安排真实模型加载。

- 数据核验：[296 条检查结果](../results/next-session-preparation/data-audit.json)。
- 语义问题与处置：[AI 初审说明](../results/next-session-preparation/assistant-review-notes.md)。
- 偏好复核表：[80 对问题/回答/材料](../results/next-session-preparation/preference-review.csv)，人工判断栏仍为空。
- 60 对数据对照：[数据说明](../data/mini_zh_ablation/README.md)。
- 本地验证范围：[准备验收记录](../experiments/2026-10-17-next-session-preparation.json)。

本机可双击根目录 `prepare_local.cmd` 再检查一次；需要可调用的 Python 3.11+。它只检查和准备，不安装 GPU 环境，不训练。Linux 对应 `bash start_next_session.sh --pilot --check-only`。

## 2. 默认一次租机做完的工作

`bash start_next_session.sh --pilot` 默认是 **full**，按依赖顺序执行：

1. 检查源码、全部离线测试、冻结数据、60 对数据对照；核对小型源码包清单（若存在）。
2. 复用符合要求的 `.venv-cu124`，缺少环境才创建安装；普通包走清华源，cu124 torch 走交大源，模型走 HF-Mirror。补齐分析依赖，检查 CUDA/BF16。
3. 若给了旧备份 ZIP，按需恢复两份原始 merged 模型，核对成员 CRC；不覆盖已有不同文件，不加载 pickle。
4. Base、原 SFT、原 DPO，各生成相同 24 道验证题，共 72 条原始预测；输出原始 EM/字符 F1、分组区间和逐题记录。
5. 从同一个原 SFT 起点依次训练四组 DPO，每组单独目录、检查点、配置和日志。
6. 七个模型统一比较。前三个模型的预测通过契约检查后复用，新增四组各生成 24 题，共新增 96 条预测。
7. 用原 SFT 对 **64 个训练问题各采样 2 个回答**，得到 128 条待审候选；保留自动评分与复核表，不自动当作偏好标签，也不使用验证/最终测试题构建训练数据。
8. 输出中文 Markdown、离线 HTML、PNG/SVG、JSON/CSV、逐题预测、候选与资源记录；自动生成快速小结果 ZIP 和 SHA256。

环境只检查/安装一次；模型依次加载，不并发占 GPU。默认不重新训练已完成的原 SFT/DPO，不重新生成已确认可复用的原模型答案。所有新任务都完成或明确失败后结束，不自动充值或租机。

## 3. 四组训练如何比较

共同设置：同一 SFT merged、LoRA r=16/alpha=32、β=0.1、sigmoid、seed=42、有效 batch=4、同一模板、同一验证集。它们是预先声明的单种子探索，不保证任何一组更好。

四组新训练各保留最近 2 个完整 checkpoint，并保存最终 adapter/merged；减少数据盘占用，原始实验的检查点和备份不改动。新增观察会计数实际输入并进行必要同步，因此计时包含观测开销，不作为纯 kernel 性能基准。

| 名称 | 训练数据 | 学习率 | 步数 | 比较目的 |
|---|---:|---:|---:|---|
| 原 DPO（已有） | 原 64 对 | 5e-6 | 16 | 已完成训练，明天补独立生成基线 |
| dpo-lr1e5 | 原 64 对 | 1e-5 | 16 | 学习率对照 |
| dpo-steps48 | 原 64 对 | 5e-6 | 48 | 训练长度对照，日程随总步数重新计算 |
| data-filtered60 | 移除 4 对歧义候选后的 60 对 | 5e-6 | 15 | 候选过滤组 |
| data-control60 | 保留这 4 对、移除另 4 对的 60 对 | 5e-6 | 15 | 等量数据对照 |

两组 60 对共享 56 对，重点比较 filtered60 − control60；与原 64 对相比还存在数据量和更新数变化。数据过滤来自 AI 初审，原标签仍是规则答案交换，不改称人工偏好。

原验证答案主指标保持不变。另有 3 道题的预声明辅助口径：管理体制题移除“全日制”别名，分类科题接受“阿贝力龙科”，籍贯题接受“敦煌/敦煌人”。配置在 `configs/eval_answer_review.json`，报告同时列出主/辅助分数，不冒充官方修正。48 道最终测试不使用这份验证修正表。

## 4. 源码包和模型是两份东西

本地 `outputs/packages/posttrain-next-session-ready.zip` 是小型完整源码包：包含所有辅助模块、配置、数据、文档与已公开报告，**不包含模型或 Python 环境**。同名 `.sha256` 用于校验。

已有完整模型备份为 `posttrain-fast-20261016-131841-f73793.zip`，约 7.5 GiB。保留原件。若旧实例还保留模型和环境，优先直接复用，可节省重传、重下载与安装时间。

将小源码包上传到 `/hy-tmp`，在新目录解压，保留旧项目：

```bash
mkdir -p /hy-tmp/next-session
python -m zipfile -e /hy-tmp/posttrain-next-session-ready.zip /hy-tmp/next-session
cd /hy-tmp/next-session/Post-Training-Algorithm-Experiment
bash start_next_session.sh --pilot --check-only
```

解压命令必须有“压缩包”和“输出目录”两个参数。运行入口旁边应有 `scripts/`、`configs/`、`data/`，不要只上传一两个脚本。也可以在新目录克隆 GitHub 项目，使用同一入口。

## 5. 情况 A：旧实例上的模型、环境和缓存还在

先确认三个路径存在：

```bash
ls /hy-tmp/Post-Training-Algorithm-Experiment/outputs/sft-mini-zh/merged/config.json
ls /hy-tmp/Post-Training-Algorithm-Experiment/outputs/dpo-mini-zh/merged/config.json
ls /hy-tmp/Post-Training-Algorithm-Experiment/.venv-cu124/bin/python
```

在刚解压的新源码目录运行：

```bash
bash start_next_session.sh --pilot \
  --model-root /hy-tmp/Post-Training-Algorithm-Experiment \
  --python /hy-tmp/Post-Training-Algorithm-Experiment/.venv-cu124/bin/python \
  --cache-root /hy-tmp/Post-Training-Algorithm-Experiment/.cache
```

这样复用旧模型、训练环境和 HF 缓存；只补缺少的分析包。原训练目录和旧代码不被覆盖。若路径不存在，使用情况 B。

## 6. 情况 B：新实例，只有完整 ZIP 备份

把原备份上传或从自己已登录的云存储下载到 `/hy-tmp`。账号密码留在平台登录流程中，不写入脚本或 GitHub。

```bash
bash start_next_session.sh --pilot \
  --archive /hy-tmp/posttrain-fast-20261016-131841-f73793.zip
```

脚本自动创建隔离环境、安装依赖、恢复原始两份 merged，再执行完整会话。恢复路径为新项目 `outputs/next-session/restored/original-gpu-pilot/`。恢复选取模型文件而非全部 7.5 GiB 内容；每个选中成员的 CRC 在完整读取时检查。ZIP 清单核对与选中成员 CRC 不等于对全部未选中成员重新做 CRC。

恢复过程中中断，再跑相同命令会核对已写入前缀并续写；已有不同模型文件会报错并保留，避免覆盖。服务器实际文件名不同时，只改 `--archive` 后面的路径。

## 7. 时间、空间和失败重跑

- 默认完整会话执行时限为 90 分钟，单个子进程上限 45 分钟；预留约 2 分钟保存小结果。可以显式使用 `--max-session-minutes 120` 调整。
- 上限用于限制脚本执行，**不是账单限额或实例自动关机**。下载、导出、后台服务和关机时刻都影响实际费用。
- 默认每个大型阶段前要求至少 10 GiB 空闲；原 ZIP、环境、模型缓存、两份恢复模型与四组新产物可能接近 50GB 数据盘容量。先 `df -h /hy-tmp`。不足时会停止，不自动删除旧备份或模型；可以准备更大数据盘，或在确认备份后手动整理明确不再需要的内容。
- 不要同时开两个完整会话。入口使用项目锁，检测已有训练进程，超时/中断会清理子进程组。
- 训练有完整检查点时从 latest 恢复；预测按已保存 ID 继续；只修复被中断的 JSONL 最后一条，并保留修复前副本。数据、模板、版本、模型或解码变化会拒绝混用输出。
- 失败或中断也会尝试打包已有小结果。只要配置没改，重新执行同一条命令即可继续。
- 改超参数或修改数据应使用新目录，例如 `--output-root outputs/next-session-v2`；不能在旧输出里改训练契约。

默认完整任务是 `--task full`。若本次只做评测，在情况 A/B 命令上增加 `--task evaluate`；若要评测加四组对照、跳过候选采样，则增加 `--task ablate`。

## 8. 结果保存、完整恢复与退出

主要结果在新项目：

```text
outputs/next-session/
  validation/                 原 Base/SFT/DPO：预测、评分、逐题表、报告
  ablation-validation/        七模型统一对比，主/辅助指标，PNG/SVG
  ablations/                  四组训练的 checkpoint、adapter、merged、逐段 telemetry
  candidates/                 128 条训练样本候选及待审表
  configs/                    实际运行的配置与评测计划
  runs/<时间-ID>/              分步日志、状态、设备级 GPU 采样
```

结束时在新项目的上一级打印 `next-session-results-*.zip` 路径，例如 `/hy-tmp/next-session/next-session-results-....zip`。这是轻量结果包，不含优化器和模型权重。下载它和 `.sha256`；本地验证 ZIP CRC 后查看报告。

如果要继续训练，另做明确选择的完整备份。以下命令把四组新训练及其必要的 SFT 起点一并保存，耗时和体积会大于小结果包：

```bash
python scripts/backup_run.py \
  --include outputs/next-session/ablations \
  --include outputs/next-session/restored/original-gpu-pilot/outputs/sft-mini-zh/merged
```

上例适用于情况 B。情况 A 的 SFT 起点在旧项目中，应保留旧完整备份，同时在新项目运行 `python scripts/backup_run.py --include outputs/next-session/ablations` 备份四组新训练。DPO adapter 依赖 SFT merged，单独保存一个 adapter 不能代替完整恢复包。

备份采用 ZIP_STORED，避免 gzip 压缩等待，显示进度并写入文件摘要；不会自动上传云存储。确认离实例副本可读后，到平台控制台关机。关闭 SSH 终端只会断开连接，不能代替控制台关机。

## 9. 回本地分析、下一轮与最终测试

小结果 ZIP 应解压到独立目录，保留原路径结构；不要直接覆盖现有 `outputs/`。进入项目后可用分析环境重建，例如：

```bash
python scripts/eval_suite.py aggregate --output outputs/imports/next-session-results/outputs/next-session/ablation-validation
```

以上路径是示例，按实际解压目录调整。汇总使用已记录的模型身份，支持 Linux 采集后在 Windows 分析；不需要本地重新加载模型。安装 `requirements.analysis.txt` 后可重建图表；代码和数据/答案策略摘要必须与运行版本相符。

先看原始主分数、辅助分数、置信区间、停止行为、逐题差异与候选质量，再决定哪些方案值得重复随机种子。单次对照不证明普遍提升。48 题最终测试仍默认不执行；方案确定后才单独运行：

```bash
bash start_next_session.sh --pilot --task evaluate --final-test
```

需要恢复或复用路径时，附加情况 A/B 的参数。这个命令默认比较原 Base/SFT/DPO。若要测试入围的新模型，先复制 `configs/next_session.json` 到 `outputs/next-session/final-selected-plan.json`，根据验证结果填写选中的模型目录，再添加 `--plan outputs/next-session/final-selected-plan.json --final-test`；使用 `--task evaluate`，不在最终测试上反复挑最佳模型。
