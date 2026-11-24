# 中文阅读问答后训练实验

**最终 SFT 在 256 道验证题中有 227 道答案完全匹配，EM 为 88.67%，字符 F1 为 95.27%，每题均自然停止。** 项目在 Qwen2.5-1.5B Base 上用 LoRA 做监督微调，让模型从给定材料提取简短、完整的答案。随后逐层或逐方向屏蔽 LoRA。关闭全部 LoRA 分支后，48 道复核题的自然停止数由 48 降到 0。

| 阅读入口 | 内容 |
| --- | --- |
| [当前项目文档](docs/README.md) | 按实验、数据、运行、结果和复现导航 |
| [最终实验报告](docs/25-final-report.md) · [PDF](docs/latex-review/main.pdf) · [LaTeX 源码](docs/latex-review/README.md) | 数据、SFT、EOS 修复、错题及 LoRA 屏蔽干预 |
| [最终 SFT 数据与结果](results/2026-11-21-sft-lora-study/README.md) | 逐题预测、LoRA 奇异谱、指标复算和训练记录 |
| [早期 EOS 故障诊断](experiments/2026-10-18-eos-diagnosis/README.md) | 旧配置的停止异常与权重结构检查 |
| [运行说明](docs/24-sft-study.md) · [发布附件与复现](docs/25-final-release.md) | 上云、环境、模型分卷恢复、评分复算 |

## 源码目录

- `data/reading_zh_reviewed_v3/` 保存冻结的训练、验证与历史测试数据、许可及来源。
- `scripts/01_sft.py` 是训练入口。
- `start_sft_study.sh` 启动最后一轮 SFT，负责模型导出、逐题分析和 OSS 备份。
- `scripts/sft_lora_study.py` 计算 LoRA 更新的奇异谱并执行屏蔽。
- `receive_sft_study.cmd` 接收和校验已上传 OSS 的结果。

最终 adapter、完整推理权重、第 384 步 checkpoint 和原始运行记录见 [GitHub Release 附件](https://github.com/gly66666666/Post-Training-Algorithm-Experiment/releases/tag/sft-study-2026-11-21)。报告中的成绩来自开发过程中使用的生成验证集。另有 508 道历史测试题曾用于数据修订。
