# 恒源云 SFT 与 LoRA 方向研究

训练使用固定版本的 Qwen2.5-1.5B Base 和已审核的 v3 数据，包含 3062 条训练样本、128 条 SFT 验证样本及 256 道生成评测题。LoRA rank 为 16，训练同时开放 Qwen 的 EOS 行。另用 5 道固定题做历史回归检查。

## 恒源云启动

选用单卡 Linux 实例，建议至少 16 GiB 显存和 40 GiB 可用数据盘。新训练的数据盘预检要求至少 25 GiB 实际空闲空间。优先选支持 BF16 的 PyTorch GPU 镜像。最终运行使用 RTX 4090 48G、PyTorch 2.6.0+cu124、Transformers 4.56.2、TRL 0.22.2 和 PEFT 0.17.1。

把云端 ZIP 放到 `/hy-tmp`，然后执行以下命令。

```bash
cd /hy-tmp
unzip -q posttrain-sft-study-20261120.zip
cd Post-Training-SFT-Study
bash start_sft_study.sh --check-only
bash start_sft_study.sh
```

`--check-only` 核验解包的源码和冻结数据，随后退出。正式启动时，按终端提示登录 OSS，程序用一个小 ZIP 测试上传和回读。默认任务 ID 为 `sft-20261120-01`，归档目录为 `oss://posttrain/sft-study/sft-20261120-01/`。新实验使用新的任务 ID，云端和本机接收命令的 `--run-id` 与 `--oss-prefix` 要对应。恢复原任务时，继续使用原目录和任务 ID。

训练在后台运行，启动终端默认跟随日志，传入 `--detach` 可在启动后返回。用 `bash start_sft_study.sh --status` 查看状态，用 `tail -F outputs/sft-study/sft-20261120-01/console.log` 查看实时日志。任务状态变为 `complete` 且所需产物已在本机核验后，即可关机。

## 恢复方式

* 基座下载会探测配置镜像、HF-Mirror、Hugging Face 和 ModelScope 的可用线路。程序优先复用镜像已有的 PyTorch，环境验证通过后启动训练。安装剩余依赖时可切换 pip 源。
* 程序按空闲显存选择 micro-batch 8、4、2 或 1，并通过梯度累积把有效 batch 固定为 8。前两步计入正式训练。若两步前出现显存不足，程序会降低配置。形成有效 checkpoint 后保持原批次，可尝试一次 CPU 激活卸载来恢复。
* adapter 和 merged 导出后立即排队上传，分析并行运行。程序把每份产物上传 OSS、完整回读并校验，随后发布接收回执。传输出错时保留 ZIP 和上传记录供重试。
* 日志显示 `resume_needed` 时，在原目录重跑启动命令，从已保存的阶段继续。遇到 SIGKILL、整机清盘、持续断网或实例到期时，先恢复可用实例和网络，再检查保留的 checkpoint 或 OSS 备份。

## Windows 接收

本机建议预留至少 8 GiB。解压 Windows 接收包后，双击 `receive_sft_study.cmd`，云端 ZIP 中也有同名入口。登录后，程序等待各产物的回执，下载 ZIP 并核对 SHA256。默认解包、核对逐文件哈希并清理临时 ZIP。传入 `--keep-zips` 时，接收程序直接保留已校验的 ZIP。默认目录为 `D:\download\sft-study\sft-20261120-01`。

## 完整续训 checkpoint

自动接收的产物是 `adapter`、`merged`、`evaluation`、`inventory` 和 `results`。要保留新运行的优化器、学习率调度和随机数状态，在云端归档整个 `outputs/sft-study/<任务ID>/training/batch-<实际批次>/checkpoint-384/`，并随包保存同一任务目录下的 `configs/sft-batch-<实际批次>.json` 和 `training-choice.json`。

## 查看结果

本机任务目录的 `results/analysis/REPORT.md` 汇总屏蔽实验。用结果索引查找逐题预测、错题、LoRA 奇异谱和复核记录。 [最终实验结果索引](https://github.com/gly66666666/Post-Training-Algorithm-Experiment/tree/main/results/2026-11-21-sft-lora-study)

OSS 安装及账号操作见 [恒源云官方说明](https://www.gpushare.com/docs/best_practices/oss/)。
