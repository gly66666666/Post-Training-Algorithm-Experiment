# 中文阅读问答 SFT 文档

12 月完成了 4 种 LoRA rank、3 个随机种子的 12 组实验。评测包括 256 道原验证题、256 道外部真实题和 96 道成对诊断题，并补齐了 EOS 行与 LoRA 分支的四组干预。 [12 月实验报告](../results/2026-12-08-sft-rank-study/README.md)

| 内容 | 文档 |
| --- | --- |
| 12 组 rank 对比、EOS 四组干预和 SVD 压缩 | [12 月实验报告](../results/2026-12-08-sft-rank-study/README.md) · [逐种子指标](../results/2026-12-08-sft-rank-study/metrics.json) |
| 完整实验、典型错题和 LoRA 屏蔽结论 | [11 月实验报告](25-final-report.md) |
| 恒源云重跑，查看进度，下载结果 | [11 月 SFT 运行指南](24-sft-study.md) |
| 下载权重、重组分卷、查看续训 checkpoint 或复算成绩 | [发布附件与复现](25-final-release.md) |
| 查数据来源、修订记录和冻结划分 | [数据说明](../data/reading_zh_reviewed_v3/README.md) |
| 查逐题输出、EOS 概率、奇异谱和复核记录 | [11 月实验结果索引](../results/2026-11-21-sft-lora-study/README.md) |
| 阅读整套报告或修改排版源码 | [PDF 审阅稿](latex-review/main.pdf) · [LaTeX 源码](latex-review/README.md) |

## 11 月实验设置

* **数据。** 冻结版本为 `reading_zh_reviewed_v3`。3,062 条用于 SFT，128 条计算教师强制验证 loss，256 道题用于自由生成评测。
* **训练。** LoRA rank 为 16，alpha 为 32，作用于 28 层的 q、k、v、o、gate、up 和 down 投影。额外训练聊天 EOS 对应的第 151645 行。最终运行的有效 batch 为 8，学习率为 0.00005。 [实际运行配置](../results/2026-11-21-sft-lora-study/executed-sft-config.json)
* **评测与屏蔽。** 使用统一聊天模板和贪心解码，最多生成 64 个新 token。先在 12 题上筛选 55 种条件，再在 48 题上复核 6 种条件，两组按材料段落隔离。
