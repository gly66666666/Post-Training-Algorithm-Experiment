# CMRC + DRCD 全简体阅读数据 v2

当前默认训练数据版本为 `reading_zh_hans_v2`。材料、问题、SFT 回答、所有评测参考答案、偏好两侧回答和审核表全部统一为简体。来源仍分别记录，原始下载缓存不改动；旧混合简繁 v1 是历史版本，不能与本版本直接续训或比较分数。

| 文件 | CMRC2018 | DRCD 转简体 | 总量 |
|---|---:|---:|---:|
| sft_train.jsonl | 1024 | 2048 | 3072 |
| pref_train.jsonl | 512 | 1024 | 1536 对 |
| sft_validation.jsonl | 64 | 64 | 128 |
| pref_validation.jsonl | 64 | 64 | 128 对 |
| eval_validation.jsonl | 128 | 128 | 256 |
| eval_test.jsonl | 256 | 256 | 512 |

## 来源、许可与派生变更

CMRC2018 固定提交 `c0eb1b6ba219847457e6af3180da722bbeb656af`，归因 [CMRC2018 authors](https://github.com/ymcui/cmrc2018)，CC BY-SA 4.0，原许可见 `CMRC_LICENSE.txt`。DRCD 固定提交 `b944790de5af02c5fbb7cd9cb1473d27d169eebf`，归因 [Delta Research Center / DRCD](https://github.com/DRCKnowledgeTeam/DRCD)，CC BY-SA 3.0，原声明见 `DRCD_COPYRIGHT.md`。保留逐来源归因与许可，不用代码许可证替代数据许可证。

派生变更包括筛选、分组、选题、消息模板、规则答案交换，以及本版本新增的全量繁转简、答案跨度重算和转换后重新审核。`manifest.json` 记录原始 URL/提交/Git blob/SHA256、转换策略及每个输出文件 SHA256。`script=Hans` 表示实际训练文字；`source_script=Hant` 表示 DRCD 原始来源为繁体，不意味着模型收到繁体。原始题号、官方 split 和文章 ID 保留。

## 转换与答案位置

固定 `opencc-python-reimplemented==0.1.7`、`tw2s`，最多四轮（包括稳定性检查）转换到不再变化；部分材料第一次转换后仍有“於”等字，因此不能只调用一次。使用 `tw2s` 处理“有著/沿著→有着/沿着”等台湾字形，同时保留“著名、著作、乾隆”等适当用字；不启用 `tw2sp` 的地区词汇替换。CMRC 也执行同一处理，避免仅根据数据集名称假设不存在繁体。

转换完整材料、问题、每个参考答案及偏好负例。每个原答案必须精确匹配原始 `answer_start`。仅当“转换完整材料 == 转换前缀 + 转换答案 + 转换后缀”成立时，接受新答案位置，偏移等于转换后前缀长度。跨答案边界而无法证明的候选剔除，不通过随意 `find()` 移到另一处重复答案。转换后别名合并，偏好规则重新审核，再用简体材料去重。

`gold_answer_starts`、`rejected_answer_start` 是简体材料中的位置；`source_gold_answer_starts`、`rejected_source_answer_start` 保留原始位置。`source_context_sha256`、`source_question_sha256`、`source_answer_sha256s` 和负例源答案摘要是原始字符串经项目 canonical JSON 编码后的 SHA256（`data_contracts.digest`），供缓存来源校验，并非文件 SHA。不把繁体原文复制进训练字段。

“简体合规”的可复核标准为固定 OpenCC tw2s 稳定结果；不粗暴删除简繁共用字、正常专名，不把台湾词汇任意改写为大陆表达。这是文字转换和跨度验收，不能证明所有原 QA 标注的语义质量。

## 隔离和偏好审核

六集合全局一段材料只选一题，以简体材料 + NFKC/空白/大小写归一化计算 group_id。训练排除全部官方 dev/test 材料，以及旧 mini 六集合的全部 296 段。CMRC 最终测试是公开 dev 的独立段落，非官方隐藏测试；DRCD 取官方 test 子集。段落级去重不能排除所有语义近重复、文章相关性或预训练污染。

选择在转换后重新进行，以 seed=42 与材料哈希固定顺序；本版本不承诺沿用 v1 全部题目，实际成员变更见准备回执。材料长度原筛选 80～700 字符、中文至少 30%，答案 1～40 字符；偏好两侧 2～24 字符。运行前检查真实 tokenizer 长度及 assistant mask。

偏好 chosen 来自原人工 QA；rejected 来自同材料另一题的答案，标为 `rule_constructed`。逐对核对来源和跨度，过滤别名包含、长度/类型捷径、部分复数含糊问法、答案出现在问题中、边界/不确定性、字符高度重合和相似问题。全部 1664 对均自动审核；**没有逐对人工偏好批准，规则不证明负例必错。** CSV 人工判断栏为空，人工审核请复制表格，修改后再生成新冻结版本。

## 使用与评测

默认 `bash start_reading_cloud.sh` 从固定 Base 新训 SFT→三组 DPO→五模型同题生成→分来源报告→完整备份；新输出目录 `outputs/reading-hans-session`。旧扩容版 checkpoint、预测或数据契约不可混用。国内源和完整命令见 [上云说明](../../legacy-docs/14-reading-cloud.md)。

主 EM/字符 F1 使用冻结简体答案和未经转换的模型输出。辅助 t2s 分数另列，同时报告原始输出中仍可转换的繁体题数和简体输出比例；不能以辅助分数代替文字合规。简体比例不代表回答正确，空输出也可能通过文字检查。指标为项目自定义，不称官方榜单成绩。本版本已完成真实RTX 3090运行：SFT/三组DPO和五模型256题生成对照。全模型EM=0、全部输出到达64-token上限，结束/重复问题尚未修复；详见[真实报告](../../experiments/2026-10-17-reading-hans-run/README.md)。这不改变本冻结数据的JSONL和manifest字节。

```bash
python scripts/prepare_reading_zh.py --audit --script-audit
# 有固定来源缓存时，进一步核对原文、原位置和转换结果
python scripts/prepare_reading_zh.py --audit --source-audit --offline
```

全量验收、成员变更与真实 tokenizer 检查见 [准备回执](../../experiments/2026-10-17-reading-hans-preparation.json) 和 [简体转换结果](../../results/reading-hans-preparation/data-audit.json)。
