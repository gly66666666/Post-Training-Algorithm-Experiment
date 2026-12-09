# 中文阅读问答后训练实验

项目在 Qwen2.5-1.5B Base 上用 LoRA 做监督微调，让模型从给定材料提取简短、完整的答案。12 月完成了 4 种 rank、3 个种子的 12 组实验。rank 16 在原验证集上的平均 EM 为 **89.84%**，在成对诊断上为 **92.71%**。rank 8 和 16 在外部真实题上均为 **64.58%**。 [12 月结果报告](results/2026-12-08-sft-rank-study/README.md)

| 阅读入口 | 内容 |
| --- | --- |
| [12 月 rank、EOS 与扩展评测](results/2026-12-08-sft-rank-study/README.md) · [指标](results/2026-12-08-sft-rank-study/metrics.json) | 12 组重训，608 道题，四组 EOS 干预和 SVD 截断对照 |
| [当前项目文档](docs/README.md) | 按实验、数据、运行、结果和复现导航 |
| [11 月实验报告](docs/25-final-report.md) · [PDF](docs/latex-review/main.pdf) · [LaTeX 源码](docs/latex-review/README.md) | 数据、SFT、EOS 修复、错题及 LoRA 屏蔽干预 |
| [11 月 SFT 数据与结果](results/2026-11-21-sft-lora-study/README.md) | 逐题预测、LoRA 奇异谱、指标复算和训练记录 |
| [早期 EOS 故障诊断](experiments/2026-10-18-eos-diagnosis/README.md) | 旧配置的停止异常与权重结构检查 |
| [运行说明](docs/24-sft-study.md) · [发布附件与复现](docs/25-final-release.md) | 上云、环境、模型分卷恢复、评分复算 |

## 源码目录

- `data/reading_zh_reviewed_v3/` 保存冻结的训练、验证与历史测试数据、许可及来源。
- `scripts/01_sft.py` 是训练入口。
- `start_sft_study.sh` 启动 11 月的 SFT，负责模型导出、逐题分析和 OSS 备份。
- `scripts/sft_lora_study.py` 计算 LoRA 更新的奇异谱并执行屏蔽。
- `receive_sft_study.cmd` 接收和校验已上传 OSS 的结果。

11 月发布的 adapter、完整推理权重、第 384 步 checkpoint 和原始运行记录见 [GitHub Release 附件](https://github.com/gly66666666/Post-Training-Algorithm-Experiment/releases/tag/sft-study-2026-11-21)。该轮报告的成绩来自开发过程中使用的生成验证集。另有 508 道历史测试题曾用于数据修订。
