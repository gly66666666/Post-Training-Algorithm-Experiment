# 最终发布附件与复现

GitHub Release 使用标签 `sft-study-2026-11-21`。附件来自本机接收并逐文件校验的实验产物。仓库正文保存报告、数据、代码、逐题验证记录和主要统计，Release 保存大文件以及完整原始结果。

| 文件 | 内容 |
| --- | --- |
| `sft-reader-adapter.zip` | 196 组 LoRA A/B、训练后的 EOS 行、配套 tokenizer 和第 384 步导出记录 |
| `sft-reader-merged.zip.part01`、`part02`、`MERGED-PARTS.json` | 完整推理权重、配置和 tokenizer 的分卷及校验文件 |
| `checkpoint-384-sft-20261120-01.zip` | 完整第 384 步 checkpoint，含优化器、调度器、随机数状态和训练配置 |
| `sft-study-raw-evidence.zip` | 所有基线、筛选、复核和历史对照的逐题记录，源配置、运行日志和接收回执 |
| `posttrain-sft-study-20261120.zip`、`receive-sft-study-windows-20261120.zip` | 此次实际使用的云端运行包与 Windows 接收包 |
| `SHA256SUMS.txt` | 附件的 SHA256 清单 |

GitHub 每个 Release 附件需小于 2 GiB，因此把约 3.1 GB 的 merged ZIP 拆成两卷。下载两卷和 `MERGED-PARTS.json` 到同一目录，在仓库根目录运行：

```bash
python scripts/restore_merged_release.py /path/to/downloaded/assets
python -m zipfile -e /path/to/downloaded/assets/sft-reader-merged.zip /path/to/models
```

重组程序校验每卷和全包 SHA256，再检查 ZIP CRC。解压后用 Transformers 的 `AutoModelForCausalLM.from_pretrained` 和 `AutoTokenizer.from_pretrained` 加载 `merged/`。对 adapter 做研究时，使用固定 revision 的 Qwen2.5-1.5B Base 和此包内的 tokenizer。原训练的 384 步已经完成。另开训练阶段需要指定新的数据、步数和调度策略；如需保留优化器状态，使用 checkpoint 附件及其原始运行配置。

SFT 从零复现见 [恒源云运行说明](24-sft-study.md)。报告中的生成指标可以用仓库内的 `scripts/06_eval_mini.py score` 和 `results/2026-11-21-sft-lora-study/validation-predictions.jsonl` 复算。

```bash
python scripts/06_eval_mini.py score \
  --data data/reading_zh_reviewed_v3/eval_validation.jsonl \
  --predictions results/2026-11-21-sft-lora-study/validation-predictions.jsonl \
  --output outputs/final-score-recomputed.json
```

发布的模型基于 [Qwen2.5-1.5B Base](https://huggingface.co/Qwen/Qwen2.5-1.5B)，模型包附带上游 Apache 2.0 许可证和修改说明。CMRC2018 与 DRCD 数据的原许可证和来源见 [数据目录](../data/reading_zh_reviewed_v3/README.md)。
