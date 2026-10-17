# CMRC + DRCD 扩容后，一次上云完成训练、评测和对照

本版本从固定 Qwen2.5-1.5B Base 重新开始；新数据集叫 `reading_zh_v1`。旧 mini 实验保留，不能把新旧数据上的分数直接相减作为算法提升。本页中的真实 GPU 训练尚待执行。

## 1. 已准备的数据

| 集合 | CMRC，简体 | DRCD，保留繁体 | 合计 |
|---|---:|---:|---:|
| SFT 训练 | 1024 | 2048 | 3072 |
| 偏好训练 | 512 | 1024 | 1536 对 |
| SFT 过程验证 | 64 | 64 | 128 |
| 偏好过程验证 | 64 | 64 | 128 对 |
| 生成验证 | 128 | 128 | 256 |
| 最终测试 | 256 | 256 | 512 |

每条数据保留来源、原始题号、提交版本、官方 split、答案跨度、简繁体和许可证。CMRC 为 CC BY-SA 4.0，DRCD 为 CC BY-SA 3.0，具体原始归因随数据附带。最终测试采用 CMRC 公开 dev 的独立段落及 DRCD 官方 test 的子集，不称 CMRC 官方隐藏测试。

六个集合以 OpenCC t2s + NFKC/空白归一化后的材料分组去重，实际训练文本不转简体。官方 dev/test 中出现的材料不进入训练；旧 296 条 mini 材料也全部排除。检查是规范化段落级去重，不保证语义近重复、跨文章依赖或预训练污染全部消除。

“审核后的偏好”指逐对通过来源、答案跨度、别名重叠、长度、类型捷径、复数/含糊问法、相似问题等自动风险审核。chosen 来自原人工 QA，rejected 来自同材料另一题；仍标为 `rule_constructed`。**没有逐对人工偏好批准，也没有声称规则能证明负例必错。** `data/reading_zh_v1/preference-review.csv` 含全部训练和验证偏好，人工判断栏保留为空。后续人工复核请复制一份，修改标签后必须生成新的冻结版本。

## 2. 本地检查和上云包

双击根目录 `prepare_local.cmd`，或使用 Python 3.11+：

```powershell
python scripts/run_reading_session.py --check-only
```

本地检查不安装 GPU 依赖、不下载模型、不训练。源码包 `outputs/packages/posttrain-reading-ready.zip` 含完整脚本、配置、冻结数据与说明；同目录 `.sha256` 校验文件对应本包。它不包含 Python 环境或模型。**此次从 Base 新训，不需要上传旧 7.5 GiB 模型包。**

## 3. 新服务器只执行这一段

先把 `posttrain-reading-ready.zip` 上传到 `/hy-tmp`。在服务器终端复制整段：

```bash
mkdir -p /hy-tmp/reading-session
python -m zipfile -e /hy-tmp/posttrain-reading-ready.zip /hy-tmp/reading-session
cd /hy-tmp/reading-session/Post-Training-Algorithm-Experiment
bash start_reading_cloud.sh
```

选择新目录，避免覆盖旧项目。`zipfile -e` 后必须同时给压缩包和目标目录。脚本会检查数据与源码 SHA、运行离线测试、创建或复用固定 cu124 环境、安装依赖、检查 CUDA/BF16、全量检查 tokenizer 长度，再开始 GPU 训练。普通包走清华源，torch cu124 走交大源，模型走 HF-Mirror。依赖固定版本见 `requirements.train.cu124.txt`、`requirements.analysis.txt` 和 `requirements.reading.txt`。

预装 Python 中无需先安装 transformers/yaml，入口会使用镜像基础 Python 创建训练环境。实际训练固定 torch 2.6.0+cu124、Transformers 4.56.2、TRL 0.22.2、PEFT 0.17.1。

旧实例的训练环境和缓存仍在时，可以直接复用，路径按实际修改：

```bash
bash start_reading_cloud.sh \
  --python /hy-tmp/Post-Training-Algorithm-Experiment/.venv-cu124/bin/python \
  --cache-root /hy-tmp/Post-Training-Algorithm-Experiment/.cache
```

源码/数据包自身在新目录中运行；旧模型不会作为本轮 SFT 起点。

## 4. 默认一次做完的实验

三个根目录入口 `start_reading_cloud.sh`、`start_next_session.sh`、`start_cloud_cn.sh` 默认都进入本扩容流程。旧 mini 入口需显式加 `--pilot`（适用于后两个入口），旧数据及训练核心脚本保持原样。

| 模型 | 数据 | 学习率 | 优化器更新 | 起点 |
|---|---|---:|---:|---|
| Base | 不训练 | — | — | 固定 Qwen2.5-1.5B 提交 |
| SFT | 3072 条 | 1e-4 | 384 | Base |
| DPO | 1536 对 | 5e-6 | 384 | 本轮 SFT merged |
| DPO 学习率对照 | 同 1536 对 | 1e-5 | 384 | 同一本轮 SFT merged |
| DPO 训练长度对照 | 同 1536 对 | 5e-6 | 768 | 同一本轮 SFT merged |

SFT 有效 batch 8，DPO 有效 batch 4；LoRA r=16、alpha=32；DPO beta=0.1。步数对照会同时改变总日程及热身/余弦学习率调度，不把差异只归因为步数。所有任务顺序运行、共用一次安装；SFT 和主 DPO 会在第 2 步保存并恢复，额外两组直接训练。各组保留最近 2 个完整检查点、adapter 和 merged。

五个模型各生成相同的 256 道验证题，共 1280 条预测；统一模板、greedy、最大新生成 64 token。分别发布 CMRC/DRCD、整体 EM/字符 F1、段落分组置信区间和配对差值。保留原生简繁体主分数，并额外发布预先声明的 OpenCC t2s 辅助分数，避免把繁简差异藏在一个总分里；它们不是官方榜单分数。

默认不使用 512 道最终测试选模型。单种子属于探索性实验，不保证扩大数据后必然改善。

## 5. 时间、空间、重跑

- 默认环境/训练/评测子进程预算为 180 分钟，单步骤 90 分钟；预留 2 分钟尝试保存小结果。完整模型备份在子进程预算之外另需时间，这不是整机开机时长或费用上限。
- **不会自动关机，不会自动停止平台计费。** 需要时在平台另设关机时间，并预留备份窗口。
- 每个大型阶段检查至少 10 GiB 空闲。完整模型备份前还会要求“备份载荷 + 2 GiB”空间；50GB 数据盘是否足够以实际缓存和占用为准，脚本不会自动删除模型腾空间。
- 默认完整备份会再写一份模型数据。空间不足时先保存小结果，完整备份会明确失败，原模型保留；可以选择更大数据盘或只打小结果后另行转存模型。
- 中断后在相同目录重复原命令，会验证配置、恢复 latest 检查点和已保存预测。数据、模板、解码或配置变化时拒绝混用，需要新的 `--output-root outputs/reading-session-v2`。
- 训练到最后一步但导出中断时，可从最终检查点重建导出，不重新执行优化器更新；旧的不完整导出保存在 `.previous-*`，可以核对后手动清理。
- 不同时启动两个会话。脚本使用项目锁，预算超时会终止本次子进程并尝试保存小结果。

常用命令：

```bash
# 只查看任务，不安装、不训练
bash start_reading_cloud.sh --plan-only

# 只做本地可做的检查
bash start_reading_cloud.sh --check-only

# 默认全流程，完整模型备份
bash start_reading_cloud.sh

# 只训练 SFT 并评测 Base/SFT
bash start_reading_cloud.sh --task sft

# 对已经完成的五模型重新汇总/继续预测，不重训
bash start_reading_cloud.sh --task evaluate

# 只生成轻量结果包；模型仍留在实例中，需要另外保存
bash start_reading_cloud.sh --backup-mode results

# 调整执行时限
bash start_reading_cloud.sh --max-session-minutes 240
```

## 6. 自动保存与退出

主目录为 `outputs/reading-session/`：

```text
training/sft/               本轮 SFT、完整检查点、adapter/merged
training/dpo*/              三组 DPO 及各自完整状态
configs/                    实际运行配置
validation/                 五模型预测、逐题记录、原始整体分数
validation/source-report/   下列分来源报告，最终测试另存 final-test/source-report/
runs/<时间-ID>/             步骤日志、状态、环境、设备 GPU 采样
metrics-by-source.csv       CMRC/DRCD 主分数及繁简辅助分数
paired-by-source.csv        分来源配对差值与区间
training-summary.csv        训练步数、实际处理样本和 Trainer 计时
READING_REPORT.md           source-report 下的中文报告
reading_report.html         source-report 下的独立 HTML，图已内嵌
```

成功后在项目上一级自动生成：

1. `reading-results-时间-ID.zip` 和 `.sha256`：轻量结果，供分析；不含权重。
2. `reading-models-时间-ID.zip` 和 `.sha256`：完整模型、优化器/RNG/调度器等检查点状态、必要的 SFT 起点、配置和本版本数据。保留原源码 ZIP，方便恢复。

备份用 ZIP_STORED，显示进度，不进行耗时压缩；完整包本地做 SHA256，各文件 SHA 进入 `BACKUP_MANIFEST.json`。下载后做全量 CRC：

```bash
python -m zipfile -t /path/to/reading-models-时间-ID.zip
```

先确认本地备份可读，再到平台控制台关机。模型包中 DPO adapter 依赖本轮 SFT merged，不能只保存一个 DPO adapter。

## 7. 最终测试、恢复和本地重建

最终测试在方案冻结后单独运行；默认比较保存下来的五模型，不根据该集合挑最佳 checkpoint：

```bash
bash start_reading_cloud.sh --task evaluate --final-test
```

在新服务器恢复时，先解压同版本源码包，再将模型备份解压到该项目根目录，恢复 `outputs/reading-session/training/` 的原路径。进入项目，运行原命令即可验证并续跑。模型包包含优化器状态，但来源是自己训练的可信备份；不反序列化陌生来源的检查点。

本地只重建报告无需加载模型；准备 `requirements.analysis.txt` 和 `requirements.reading.txt` 后：

```bash
python scripts/report_reading_session.py \
  --output-root outputs/reading-session \
  --evaluation outputs/reading-session/validation
```

若结果解压到独立导入目录，修改这两个路径，保留其内部结构及同版本冻结数据。

## 8. 数据重建

本地安装 `requirements.reading.txt`，执行以下命令到一个全新目录，不覆盖已冻结数据：

```bash
python scripts/prepare_reading_zh.py --out-dir outputs/reading-rebuilt
python scripts/prepare_reading_zh.py --audit --source-audit
```

原始文件固定 Git blob 与 SHA256；默认缓存到 `data/source_cache/`，不进入源码包或 Git。已有完整缓存时可加 `--offline`。人工复核表、来源归因、完整自动审核规则见 `data/reading_zh_v1/`。
