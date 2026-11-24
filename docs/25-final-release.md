# 最终发布附件与复现

模型权重、续训 checkpoint 和原始实验结果均已归档，附件在本机接收后逐文件校验。 [下载 GitHub Release 附件](https://github.com/gly66666666/Post-Training-Algorithm-Experiment/releases/tag/sft-study-2026-11-21)

| 文件 | 内容 |
| --- | --- |
| `sft-reader-adapter.zip` | 196 组 LoRA A/B、训练后的 EOS 行、配套 tokenizer 和第 384 步导出记录 |
| `sft-reader-merged.zip.part01`、`sft-reader-merged.zip.part02`、`MERGED-PARTS.json` | 完整推理权重、配置和 tokenizer 的分卷及校验文件 |
| `checkpoint-384-sft-20261120-01.zip` | 完整第 384 步 checkpoint，含优化器、调度器、随机数状态和训练配置 |
| `sft-study-raw-evidence.zip` | 所有基线、筛选、复核和历史对照的逐题记录，源配置、运行日志和接收回执 |
| `posttrain-sft-study-20261120.zip`、`receive-sft-study-windows-20261120.zip` | 此次实际使用的云端运行包与 Windows 接收包 |
| `SHA256SUMS.txt` | 附件的 SHA256 清单 |

完整 merged ZIP 约 3.1 GB，由于 GitHub Release 单个附件要小于 2 GiB，所以拆成两卷。把两卷和 `MERGED-PARTS.json` 放在同一目录，再从仓库根目录运行以下命令。

```bash
python scripts/restore_merged_release.py /path/to/downloaded/assets
python -m zipfile -e \
  /path/to/downloaded/assets/sft-reader-merged.zip /path/to/models
```

重组程序先校验每卷及整包的 SHA256，再检查 ZIP 的 CRC。解压后，用 Transformers 的 `AutoModelForCausalLM.from_pretrained` 和 `AutoTokenizer.from_pretrained` 加载 `merged/`。研究 adapter 时，加载固定版本的 Qwen2.5-1.5B Base，并使用 adapter 包内的 tokenizer。归档的 checkpoint 对应已完成的第 384 步。另开训练阶段时，指定该阶段的数据、步数和调度策略。需要保留优化器状态时，使用 checkpoint 附件及其原始运行配置。

从基座重跑 SFT 的步骤见 [恒源云运行说明](24-sft-study.md)。用 `scripts/06_eval_mini.py score` 对发布的逐题预测重新计分，即可复算报告中的生成指标。

```bash
python scripts/06_eval_mini.py score \
  --data data/reading_zh_reviewed_v3/eval_validation.jsonl \
  --predictions results/2026-11-21-sft-lora-study/validation-predictions.jsonl \
  --output outputs/final-score-recomputed.json
```

模型包附带上游 Apache 2.0 许可证和修改说明。基座模型见 [Qwen2.5-1.5B Base](https://huggingface.co/Qwen/Qwen2.5-1.5B)。CMRC2018 与 DRCD 的许可证和来源见 [数据目录](../data/reading_zh_reviewed_v3/README.md)。
