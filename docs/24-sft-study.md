# 恒源云 SFT 与 LoRA 方向研究

使用上一轮已审核的 v3 数据和固定 Qwen2.5-1.5B Base，完成 384 步正式 SFT。训练样本 3062 条，SFT 验证样本 128 条，样例评测 256 条。LoRA rank 为 16，继续训练 Qwen 的 EOS 行。另保留 5 道固定题目的 ID，用于历史回归检查。

## 恒源云启动

使用单卡 Linux 实例。建议至少 16 GiB 显存、40 GiB 可用数据盘，优先使用已经可以运行 BF16 的 PyTorch GPU 镜像。程序在启动后检查实际可用内存、磁盘和训练环境。

把云端 ZIP 放到 `/hy-tmp` 后执行：

```bash
cd /hy-tmp
unzip -q posttrain-sft-study-20261120.zip
cd Post-Training-SFT-Study
bash start_sft_study.sh
```

按提示在恒源云终端登录 OSS。程序会先上传并回读一个小 ZIP，检查个人数据空间可写。默认任务为 `sft-20261120-01`，归档到 `oss://posttrain/sft-study/sft-20261120-01/`。如果另开一次实验，为云端和本机接收命令设置相同的新 `--run-id`，并使用同一 `--oss-prefix`。同一次任务恢复时复用原目录和原 ID。

启动后终端显示进度，SSH 退出不影响后台任务。可用 `bash start_sft_study.sh --status` 查看状态，或执行 `tail -F outputs/sft-study/sft-20261120-01/console.log` 查看实时日志。再次运行相同启动命令会接上已保存的阶段。等待状态为 `complete` 和本机接收确认后再关机。

## 恢复方式

- 基座从配置镜像、HF-Mirror、Hugging Face 和 ModelScope 探测可用线路，下载块可续传。每个文件都核对固定版本的哈希。
- 环境优先复用镜像已有 PyTorch，通过运行时验证后再开始训练。需要补依赖时允许切换 pip 源。
- 从实测空闲显存选 micro-batch 8、4、2 或 1，累积步数始终使有效 batch 为 8。前两步用于真实试跑，也属于正式训练。两步前 OOM 时降配，形成有效 checkpoint 后保持批次并允许一次 CPU 激活卸载恢复。
- adapter 与 merged 都提前进入交付队列，后续研究并行继续。每份先上传 OSS、完整回读校验，再发布小回执供本机领取。传输失败保留本地 ZIP、上传记录并重试。分析按题保存，可从已记录的预测继续。
- 日志显示 `resume_needed` 时在同一目录执行原命令。SIGKILL、整机清盘、持续断网或到期时，仍需要恢复实例与网络。关闭前先在本机确认有权重。失败时尽力从完整 checkpoint 留一份恢复包，OSS 中名称以 `checkpoint-` 或 `partial-` 开头。

## Windows 接收

在 Windows 解压本机接收 ZIP，双击 `receive_sft_study.cmd`。也可以用云端 ZIP 里的同名入口。按提示在本机登录恒源云，程序会等待已经校验的产物上线，并自动下载、核对 SHA256、解包和核对逐文件 SHA256。默认保存到 `D:\download\sft-study\sft-20261120-01`，保留原始 adapter、完整 merged、阶段结果、最终报告和收据。解包成功后自动清理该次临时 ZIP。如果只想保留 ZIP，用 `--keep-zips`。本机建议至少预留 8 GiB。

只下载已经发布的文件可在本机终端运行 `receive_sft_study.cmd --once`。中断后再次运行相同命令可从本机缓存继续。自定义 run ID 时传入 `--run-id 你的任务ID`。

## 本轮研究产物

- `adapter/` 保存可做干预的 LoRA 权重、EOS 行、训练配置和最终步数记录。 `merged/` 保存完整推理权重与 tokenizer。
- `evaluation/` 保存 256 题和 4 道手写对话样例的文本、原始生成 token、逐步 EOS 概率和 rank。错误按空白、达到长度上限、答案截短、多余文字和其他不匹配分类，类别用于定位样例。
- `inventory/` 保存每一层七种投影的 LoRA 更新量、相对原权重范数、奇异值、方向的主要输入输出坐标。
- `results/analysis/REPORT.md` 汇总实际干预。脚本逐层屏蔽 LoRA，筛选模块和主方向，再在不同段落的题目复核。典型错误、首个分歧 token、正反例与 EOS 变化保留在 JSON 中。复核仍来自已有验证集，结论限于该模型与实验题目。

OSS 安装及账号操作见[恒源云官方说明](https://www.gpushare.com/docs/best_practices/oss/)。
