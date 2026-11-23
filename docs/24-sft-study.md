# 恒源云 SFT 与 LoRA 方向研究

用本指南可在恒源云复现 384 步 SFT，并把权重和分析结果接收到 Windows。训练使用固定版本的 Qwen2.5-1.5B Base 和已审核的 v3 数据，包含 3062 条训练样本、128 条 SFT 验证样本及 256 道生成评测题。LoRA rank 为 16，训练同时开放 Qwen 的 EOS 行。另用 5 道固定题做历史回归检查。

## 恒源云启动

选用单卡 Linux 实例，建议至少 16 GiB 显存和 40 GiB 可用数据盘。优先选支持 BF16 的 PyTorch GPU 镜像。启动后，程序会检查可用内存、磁盘和训练环境。

把云端 ZIP 放到 `/hy-tmp`，然后执行以下命令。

```bash
cd /hy-tmp
unzip -q posttrain-sft-study-20261120.zip
cd Post-Training-SFT-Study
bash start_sft_study.sh
```

按终端提示登录 OSS。程序用一个小 ZIP 测试上传和回读。默认任务 ID 为 `sft-20261120-01`，归档目录为 `oss://posttrain/sft-study/sft-20261120-01/`。新实验使用新的任务 ID，云端和本机接收命令的 `--run-id` 与 `--oss-prefix` 要对应。恢复原任务时，继续使用原目录和任务 ID。

任务在后台运行，退出 SSH 后会继续。用 `bash start_sft_study.sh --status` 查看状态，用 `tail -F outputs/sft-study/sft-20261120-01/console.log` 查看实时日志。任务状态变为 `complete` 且本机接收并核验权重后，即可关机。

## 恢复方式

- 基座下载会探测配置镜像、HF-Mirror、Hugging Face 和 ModelScope 的可用线路。下载支持分块续传，每个文件都按固定版本核对哈希。
- 程序优先复用镜像已有的 PyTorch，环境验证通过后启动训练。安装剩余依赖时可切换 pip 源。
- 程序按空闲显存选择 micro-batch 8、4、2 或 1，并通过梯度累积把有效 batch 固定为 8。前两步计入正式训练。若两步前出现显存不足，程序会降低配置。形成有效 checkpoint 后保持原批次，可尝试一次 CPU 激活卸载来恢复。
- adapter 和 merged 导出后立即排队上传，分析并行运行。程序把每份产物上传 OSS、完整回读并校验，随后发布接收回执。传输出错时保留 ZIP 和上传记录供重试。分析按题保存，可从已有预测继续。
- 日志显示 `resume_needed` 时，在原目录重跑启动命令，从已保存的阶段继续。遇到 SIGKILL、整机清盘、持续断网或实例到期时，先恢复可用实例和网络，再检查保留的 checkpoint 或 OSS 备份。程序在失败时尝试从完整 checkpoint 打包恢复文件，OSS 对象名以 `checkpoint-` 或 `partial-` 开头。

## Windows 接收

本机建议预留至少 8 GiB。解压 Windows 接收包后，双击 `receive_sft_study.cmd`，云端 ZIP 中也有同名入口。登录后，程序等待各产物的回执，下载 ZIP 并核对 SHA256，解包后再核对逐文件哈希。默认目录是 `D:\download\sft-study\sft-20261120-01`，其中保存原始 adapter、完整 merged、阶段结果、最终报告和回执。解包成功后清理临时 ZIP。要同时保留 ZIP，使用 `--keep-zips`。

只下载已发布的文件时，在本机运行 `receive_sft_study.cmd --once`。下载中断后，重跑同一命令可续用本机缓存。自定义任务 ID 时传入 `--run-id 你的任务ID`。

## 本轮研究产物

- `adapter/` 保存用于干预实验的 LoRA 权重和 EOS 行，以及训练配置和最终步数。`merged/` 保存完整推理权重与 tokenizer。
- `evaluation/` 保存 256 道验证题和 4 条手写对话的文本、生成 token、逐步 EOS 概率和排名。按空答案、长度到顶、回答过短、多答和其他不匹配定位错题。
- `inventory/` 保存每层七种投影的 LoRA 更新范数、相对基座权重的范数、奇异值及方向的主要输入输出坐标。
- `results/analysis/REPORT.md` 汇总屏蔽实验。程序筛选层、模块和主方向，再从同一验证集选取不同段落的题目复核。逐题 JSON 记录典型错误、首个分歧 token、改善或退化的例子，以及 EOS 概率的变化。结果描述本模型在实验题目上的表现。

OSS 安装及账号操作见[恒源云官方说明](https://www.gpushare.com/docs/best_practices/oss/)。
