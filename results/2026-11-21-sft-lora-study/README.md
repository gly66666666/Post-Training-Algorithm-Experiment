# 11 月 21 日 SFT 验证与 LoRA 干预

11 月 21 日的 SFT 完成 384 步。在 256 道生成验证题上，227 道答案完全匹配，EM 为 88.67%，字符 F1 为 95.27%，每题均自然停止。训练方法和两轮成绩对比见[最终实验报告](../../docs/25-final-report.md)。

| 文件 | 内容 |
| --- | --- |
| [recomputed-metrics.json](recomputed-metrics.json) | 256 条预测的复算、历史模型配对区间、保留方向的更新量 |
| [validation-predictions.jsonl](validation-predictions.jsonl) | 原始逐题回答、生成 token、参考答案和逐步 EOS 记录 |
| [example-errors.json](example-errors.json) · [dialogue-summary.json](dialogue-summary.json) | 错题与四条手写对话 |
| [lora-inventory.json](lora-inventory.json) · [layer-energy.json](layer-energy.json) · [projection-energy.json](projection-energy.json) | 196 个投影的 LoRA 更新、奇异值及主要坐标 |
| [screen-summary.json](screen-summary.json) · [intervention-summary.json](intervention-summary.json) | 与完整 adapter 的逐题配对、筛选和复核结果 |
| [study-split.json](study-split.json) · [confirmation-plan.json](confirmation-plan.json) | 12 道筛选题、48 道复核题、5 道历史回归题和预先固定的筛选规则 |
| [adapter-vs-merged.json](adapter-vs-merged.json) · [eos-only-contrast.json](eos-only-contrast.json) | 合并前后的对比和无 LoRA 条件下的 EOS 行对照 |
| [executed-sft-config.json](executed-sft-config.json) · [trainer-log-history.json](trainer-log-history.json) | 原始训练配置与实际训练记录 |
| [local-verification.json](local-verification.json) | 权重、结果下载回执和 checkpoint 校验 |

下载完整复核记录、运行日志和权重见[发布附件与复现](../../docs/25-final-release.md)。
