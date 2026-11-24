# EOS 诊断、质量门和一次租机流程

本流程针对 2026-10-17 的同一份全简体 CMRC＋DRCD 数据及已验证模型备份。旧成绩保持原样。先诊断并验证小样本修复，再决定是否花时间做正式训练。

## 本地已经查到什么

四组旧模型的 `<|im_end|>`（151645）输出权重行完全相同，且分别与另 9 个保留 token 的行逐字节相等。模型输入嵌入与输出头绑定，没有输出偏置；旧 LoRA 只训练线性层，未训练这些权重行。因此它们对任何隐藏状态都得到相等 logits，EOS 的 softmax 概率上限是 **1/10**。这是已证实的结构约束，不是实测 EOS 概率，也不能据此声称找到了所有生成错误的唯一原因。

真实 3072 条训练和 128 条验证数据已通过 TRL 实际 collator 逐行检查：答案及 assistant EOS 都受到监督，系统/用户与 padding 被屏蔽。所有标准答案加 EOS 不超过 34 token，因此当前证据不支持“64 token 放不下答案”这一解释。

修复配置增加 PEFT `trainable_token_indices: [151645]`，只额外训练 EOS 这一行。实际 1536 维模型增加 1536 个可训练参数；不开放整张词表。原实现曾忽略这类 PEFT 配置，现已显式转发并拒绝未知字段，避免配置看似生效。微型 CPU 对照、适配器重载/合并、真实生产入口暂停恢复均单独记录在[本地诊断报告](../experiments/2026-10-18-eos-diagnosis/README.md)。**真实 1.5B 修复后的生成成绩尚未测量。**

## 1．自己电脑运行：不安装 GPU 环境、不加载真实大模型

在项目目录打开 CMD，运行：

```bat
run_local_diagnostics.cmd "D:\download\reading-models-20261017-102118-cf7c00.zip"
```

若 `python` 未在 PATH，先设置本机已有 Python 的完整路径：

```bat
set "TASK_PYTHON=C:\你的Python目录\python.exe"
run_local_diagnostics.cmd "D:\download\reading-models-20261017-102118-cf7c00.zip"
```

只做离线仓库、关卡与样本分组检查时，省略 ZIP 参数。权重检查只读取已验证 ZIP 的小片段；本机验证缓存失配时先做完整 CRC/SHA 校验，不把预分配大小当下载完成。Windows 拒绝共享写入，原下载保持原样。完整验证可能需要几分钟。首次完整验证会顺序读取整个备份，但不会把 14 GiB 权重解压或加载进内存。

若需要复跑微型训练回归，使用已有、满足 `requirements.train.cu124.txt` 的 CPU 环境（另需已有 OpenCC/分析依赖）：

```powershell
& '你的训练环境\Scripts\python.exe' tests/check_quality_cpu.py --output outputs/eos-diagnosis/cpu-verification.json
```

加 `--archive` 可以复查真实数据的实际 collator；这项集成检查要求本机已经存在同签名的 `outputs/reading-hans-model-verification.json`。无需为日常检查重复安装训练库。

## 2．上云准备

建议单卡显存至少 24 GiB，数据盘约 **100 GB**。完整流程保留旧 SFT/DPO、两组微型训练、正式 SFT、两组 DPO、最终检查点和完整备份；50 GB 盘可能训练完成但放不下完整备份。磁盘不足会先保存轻量结果，提示完整备份未完成，不自动删除模型。

需要上传：

1. 本次 `quality-diagnosis-*.zip` 源码包；它仅包含已提交源码、冻结数据和文档，不含模型或本地未提交的下载工具。
2. 已下载的 `reading-models-20261017-102118-cf7c00.zip`。若云端旧实例仍有 `outputs/reading-hans-session`，可以直接复用，无需重传模型包。

源码包从 Git 提交生成，可重复构建：

```bash
python scripts/prepare_quality_session.py --output ../quality-diagnosis-source.zip
```

在服务器终端先解压**源码包**（以下源码 ZIP 文件名换成实际上传的那个）：

```bash
cd /hy-tmp
python -m zipfile -e quality-diagnosis-source.zip /hy-tmp/quality-work
cd /hy-tmp/quality-work/Post-Training-Algorithm-Experiment
```

请使用独立 `quality-work` 目录，保留旧项目。不要手工全量解压模型 ZIP；脚本校验后只恢复原 SFT/DPO merged 与 SFT adapter。

## 3．一条命令：配环境、诊断、对照、训练、评测和备份

从模型 ZIP 开始：

```bash
bash start_quality_cloud.sh --archive /hy-tmp/reading-models-20261017-102118-cf7c00.zip
```

若旧模型还在云端项目中：

```bash
bash start_quality_cloud.sh --model-root /hy-tmp/Post-Training-Algorithm-Experiment/outputs/reading-hans-session
```

默认使用国内 PyPI、PyTorch cu124 源和 Hugging Face 镜像；沿用原锁定版本 Torch 2.6.0、Transformers 4.56.2、TRL 0.22.2、PEFT 0.17.1。镜像端点来自项目既有配置。已装好的同版本环境可通过 `--python /原项目/.venv-cu124/bin/python --setup never` 复用；缺少固定版本的分析包时会明确报错。默认 `--setup auto` 仅在需要时安装。模型 Base 使用固定 commit，镜像不可用时保留错误和缓存，不偷偷换模型。

如需指定镜像：

```bash
bash start_quality_cloud.sh --archive /hy-tmp/reading-models-20261017-102118-cf7c00.zip \
  --pypi-index https://pypi.tuna.tsinghua.edu.cn/simple \
  --torch-index https://mirror.sjtu.edu.cn/pytorch-wheels/cu124/ \
  --hf-endpoint https://hf-mirror.com
```

运行前查看全部计划，不下载、不训练：

```bash
bash start_quality_cloud.sh --plan-only
```

## 4．质量门和失败分支

| 阶段 | 内容 | 继续条件 / 失败处理 |
|---|---|---|
| 原模型诊断 | Base、旧 SFT、旧 DPO；32 题，同题 32/64/128 token；保留原始 token、逐步 EOS 概率、gold 后 EOS 排名 | 旧模型成绩差是诊断现象，继续检查；不裁剪输出抬分 |
| 序列化一致性 | 同一 Base＋SFT adapter 对照 SFT merged，32 题、64 token | 原始序列至少 95% 一致，首步 EOS 概率差≤0.02；否则停并保留证据，检查权重起点/合并数值差异 |
| 微型训练对照 | 原 SFT merged 为相同起点；32 条训练题（CMRC/DRCD 各16）；原 LoRA vs LoRA＋EOS 行；各128步，lr=1e-3 | 修复组训练题整段 EM≥90%、自然停止≥95%、非空100%、平均重复度≤0.2；失败跳过后续大训练 |
| 正式修复 SFT | 从旧 SFT merged 独立继续，3072 条，384步，lr=5e-5，开放 EOS 行 | 32 条冻结验证题整段 EM≥50%、自然停止≥95%、非空100%、重复度≤0.2；失败跳过 DPO 和完整评测 |
| DPO 对照 | 相同修复 SFT 起点，1536 对，各384步，lr=1e-6 / 3e-6，beta=0.1 | 分别保留验证结果；即使 DPO 降分仍报告两组结果，不掩盖失败 |
| 统一评测 | Base、旧 SFT、旧 DPO、修复 SFT、两组 DPO；每组256题，64 token | 输出整体/配对置信区间及图；最终512题保持不生成、不评分 |
| 备份 | 正常完成、质量门失败或运行错误均尝试保存 | 轻量 ZIP＋SHA；有足够空间时再生成模型 ZIP；不会自动关机 |

这些阈值是本次预先声明的工程验收目标，不是论文保证，也不是已经获得的成绩。32 题门只能快速拦截大故障，不能替代 256 题完整评测。自然停止由原始末尾 token 校验，空答案和重复答案不能仅靠出现 EOS 通过。输出中不得夹杂其他聊天/保留 token（原始ID≥151643且不为EOS），防止解码隐藏异常 token 后误过关。重复度定义为归一文本的重复三元字符片段比例。

正式 SFT 从旧 SFT 延续，不能把结果说成“同预算从 Base 重训”的严格消融。微型对照只改变 EOS 行是否开放；正式低学习率 DPO 与旧 DPO 的起点不同，用于修复后探索。偏好仍是自动审核的规则负例，不是人工偏好。

## 5．中断、失败和保存

退出码：`0` 完成或离线检查通过；`2` 质量门未通过；`3` 环境/运行/一致性失败；`4` 备份不完整。详细原因：

```bash
cat outputs/quality-eos-session/session-state.json
cat outputs/quality-eos-session/backup-receipt.json
```

同一命令重新运行，会复用完成的探测、验证已完成训练导出、从完整检查点续训。中断探测的原始文件保留，重新建立一次小探测，不追加重复预测。`--output-root outputs/quality-eos-session-v2` 创建独立实验；改变数据、代码或阈值必须换目录，不能篡改旧实验门槛后宣称通过。

默认总子进程预算240分钟、单步骤90分钟，并为备份预留时间；它不是云平台计费上限，备份本身可能额外耗时。超预算会终止当前子进程并保存已有检查点和证据。可以用 `--max-session-minutes` 明确改变预算。程序不会循环尝试通过质量门。

服务器终端结束不等于停止计费。下载 `quality-results-*.zip` 和模型备份（或保留已训练 adapter、完整检查点及其起点），确认校验通过，再在平台控制台关机。单独轻量结果 ZIP 不能恢复模型；续训还需要原始模型备份。本脚本不会替你删除数据或释放服务器。

## 技术依据

- [TRL 0.22.2 SFT：assistant mask 与 Qwen EOS 对齐](https://huggingface.co/docs/trl/v0.22.2/en/sft_trainer)
- [PEFT Trainable Tokens：按 token 行训练](https://huggingface.co/docs/peft/v0.17.0/en/package_reference/trainable_tokens)
- [PEFT LoRA 配置：trainable_token_indices](https://huggingface.co/docs/peft/v0.17.0/package_reference/lora)

文档说明接口用途；本机实际使用 PEFT 0.17.1 做过保存、重载、合并和恢复验证。真实 GPU 推理与修复效果仍须由上述流程验收。
