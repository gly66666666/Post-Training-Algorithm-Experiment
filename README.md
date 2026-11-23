# 中文阅读问答后训练实验

在 Qwen2.5-1.5B Base 上使用 LoRA 完成中文阅读问答 SFT，并对最终模型做逐层和奇异方向的屏蔽实验。任务是从给定材料提取简短、完整的答案，并自然停止。

**最终 SFT 在 256 道验证题中答对 227 道，EM 88.67%，字符 F1 95.27%，全部自然结束。** 屏蔽最终模型的全部 LoRA 后，48 道复核题的自然停止从 48 道降到 0 道。

| 阅读入口 | 内容 |
| --- | --- |
| [最终实验报告](docs/25-final-report.md) · [PDF](docs/latex-review/main.pdf) · [LaTeX 源码](docs/latex-review/README.md) | 数据、SFT、EOS 修复、错题及 LoRA 屏蔽干预 |
| [最终 SFT 数据与结果](results/2026-11-21-sft-lora-study/README.md) | 逐题预测、LoRA 奇异谱、指标复算和训练记录 |
| [早期 EOS 故障诊断](experiments/2026-10-18-eos-diagnosis/README.md) | 旧配置的停止异常与权重结构检查 |
| [运行说明](docs/24-sft-study.md) · [发布附件与复现](docs/25-final-release.md) | 上云、环境、模型分卷恢复、评分复算 |

## 源码目录

- `data/reading_zh_reviewed_v3/` 保存冻结的训练、验证与历史测试数据、许可及来源。
- `scripts/01_sft.py` 是训练入口。
- `start_sft_study.sh` 串联最后一次 SFT、模型导出、逐题分析和 OSS 交付。
- `scripts/sft_lora_study.py` 计算 LoRA 更新的奇异谱并执行屏蔽。
- `receive_sft_study.cmd` 接收和校验已上传 OSS 的结果。

**归档范围。** 最终 adapter、merged 权重、完整第 384 步 checkpoint，以及原始运行证据作为 [GitHub Release 附件](https://github.com/gly66666666/Post-Training-Algorithm-Experiment/releases/tag/sft-study-2026-11-21) 保存。生成验证用于项目开发及比较，历史 508 题参与过数据修订。本项目未以这两组数据报告独立测试成绩。
