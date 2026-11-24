# 云端直接运行与环境优先复用（2026-10-31）

新版上云包包含可直接在Linux运行的一键脚本。解压后使用 `bash start_quality_cloud.sh`；Windows的`.cmd`只用于本机检查，不用于Linux云端。

## 包内入口

| 文件 | 用途 |
|---|---|
| `start_quality_cloud.sh` | 自动检查/复用环境，必要时补齐依赖，再执行诊断、质量门、训练、对照、评测和备份 |
| `check_cloud_environment.sh` | 只检查环境，绝不安装包、不下载模型 |
| `check_cloud_ready.cmd` | Windows检查模型包布局、数据哈希和容量；不能代表云端GPU通过 |
| `run_local_diagnostics.cmd` | Windows仓库/权重行诊断 |

## 环境判断已经修改

旧自动逻辑要求PyTorch恰好2.6.0、CUDA运行时恰好12.4，并要求若干依赖精确相等。新版自动入口改为**按实际能力检查**，不因CUDA/PyTorch的小版本标签不一致就重建环境。

依次检查：显式`--python`；项目指定虚拟环境；当前激活的venv/conda；入口正在使用的Python；项目其他`.venv*`。显式指定Python时只检查该解释器。启动脚本保留当前激活环境，不再自动退回基础Python。

检查内容：

1. 导入实际PyTorch、训练/绘图依赖，并记录版本。
2. 在云端执行小型BF16矩阵反向和SDPA反向，判断真实GPU/驱动可用性，而不是对比`nvidia-smi`、`nvcc`与`torch.version.cuda`的字符串。
3. 用本地构造的随机微型模型检查SFT、assistant mask、EOS单行训练、checkpoint恢复、adapter合并、DPO准备和一步训练；不下载真实模型。
4. 检查报告接口和冻结的数据转换依赖。OpenCC0.1.7仍按数据契约固定，它是小依赖，不会触发PyTorch大包重装。

处理规则：

- **能力通过：直接复用，零安装。** 不要求torch恰好2.6.0，也不要求CUDA恰好12.4。
- **已有Torch能用，只缺小依赖或训练接口不兼容：** 创建本项目自己的小型隔离子环境，继承现有Torch。仅安装缺少的小包；真实接口失败时修复小型训练栈。pip约束锁住当前Torch及已安装的NVIDIA CUDA/Triton包版本，禁止解析器顺带换装这些大包。不会改写原环境。
- **Torch确实缺失、是CPU构建，或不支持本工作流必要的checkpoint恢复：** 记录具体原因后，才可能使用独立的已验证cu124备用环境；不会覆盖原环境。不是因为CUDA标签不同而下载。
- **GPU/驱动/BF16实际失败：** 停止并报告，不盲目反复重装环境。
- 小型子环境安装中断后，只有本程序创建且来源记录匹配的目录可以续装；其他目录保留。

CUDA存在小版本兼容机制，但有功能限制，所以以实际运算检查为准，见[NVIDIA说明](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html)。

## 一个真实必要限制：旧PyTorch的检查点恢复

本项目包含暂停、优化器及RNG恢复。当前使用的Transformers检查点读取接口要求PyTorch至少2.6，而不是恰好2.6.0；2.5.1虽然可能能做GPU运算，仍可能无法通过该恢复接口。本包会明确记录`checkpoint_reader`原因，不绕过库的安全检查。依据：[Transformers4.56.2源码](https://github.com/huggingface/transformers/blob/v4.56.2/src/transformers/utils/import_utils.py#L1630)、[PyTorch官方修复说明](https://github.com/pytorch/pytorch/security/advisories/GHSA-53q9-r3pm-6pq6)。

`requirements.train.cu124.txt`和`00_check_cu124.py`仍保留为严格基准/备用配置，**不再是新自动入口的环境复用门槛**。环境版本不同可能影响数值复现，实际版本写入`environment-selection.json`和训练环境快照；真实模型质量仍要过原有质量门。

## 云端操作

上传新版源码包`quality-reuse-2026-10-31.zip`和原模型包到`/hy-tmp`。独立解压，保留旧项目：

```bash
cd /hy-tmp
python -m zipfile -e quality-reuse-2026-10-31.zip /hy-tmp/quality-work-20261031
cd /hy-tmp/quality-work-20261031/Post-Training-Algorithm-Experiment
```

可先只检查（不会下载或安装）：

```bash
bash check_cloud_environment.sh
```

如果原环境在其他目录：

```bash
bash check_cloud_environment.sh --python /原环境/bin/python
```

完整执行，默认已包含先检查、再决定是否安装：

```bash
bash start_quality_cloud.sh \
  --archive /hy-tmp/reading-models-20261017-102118-cf7c00.zip \
  --output-root outputs/quality-eos-session-20261031
```

如果你要求整个运行**绝不安装任何依赖**，追加`--setup never`。环境通过就继续；确有缺项就退出并说明。若指定了外部解释器，完整命令也追加同一个`--python /原环境/bin/python`。

默认`--setup auto`先复用，缺少小依赖时才补齐。兼容旧命令的`--setup always`也不会强制重装一个已经通过检查的Torch环境；它会重新实测能力。

环境决策记录：完整流程的`outputs/quality-eos-session-20261031/runs/*/environment-selection.json`。只检查入口的结果在`outputs/environment-check/`。`reuse_without_installation`表示零安装；`reuse_torch_in_isolated_overlay`表示只补齐小依赖、保留Torch；`isolated_fallback_for_actual_core_failure`表示确有核心失败才使用备用环境。

本机没有GPU时，检查入口默认会失败，这是预期行为。`--allow-cpu`仅供本地微型工程验证，不可用它代替云端CUDA验收；完整训练入口不会用CPU执行1.5B模型。

本次本地证据见[环境复用验收](../experiments/2026-10-31-environment-reuse/README.md)。后续质量门、评测、容量估算和备份方式见[10月30日操作说明](16-project-progress-20261030.md)。
