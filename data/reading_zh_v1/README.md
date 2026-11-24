# CMRC + DRCD 阅读理解数据 v1（历史混合简繁版）

本版已由 [全简体 v2](../reading_zh_hans_v2/README.md) 替代，不再用于默认训练或新版上云包。以下为历史版本说明，原数据保持冻结。

固定来源：CMRC2018 `c0eb1b6ba219847457e6af3180da722bbeb656af`；DRCD `b944790de5af02c5fbb7cd9cb1473d27d169eebf`。归因：[CMRC2018 authors](https://github.com/ymcui/cmrc2018)、[Delta Research Center / DRCD](https://github.com/DRCKnowledgeTeam/DRCD)。

| 文件 | CMRC | DRCD | 总量 |
|---|---:|---:|---:|
| sft_train.jsonl | 1024 | 2048 | 3072 |
| pref_train.jsonl | 512 | 1024 | 1536 对 |
| sft_validation.jsonl | 64 | 64 | 128 |
| pref_validation.jsonl | 64 | 64 | 128 对 |
| eval_validation.jsonl | 128 | 128 | 256 |
| eval_test.jsonl | 256 | 256 | 512 |

## 来源与变更

CMRC 内容采用 CC BY-SA 4.0，原许可见 CMRC_LICENSE.txt。DRCD 内容采用 CC BY-SA 3.0，原声明见 DRCD_COPYRIGHT.md。保留逐条来源许可，不以代码许可证替代数据许可。派生变更包括过滤、按材料划分、选题、消息模板转换、规则答案交换；DRCD 原繁体文本保留，未改写原答案。原始文件 URL、提交、Git blob、SHA256 和输出 SHA256 在 manifest.json。

## 隔离与评测

六集合一段材料只选一题；以 OpenCC t2s 0.1.7 + NFKC/空白/大小写归一化材料计算 group_id，检查跨来源、跨官方划分与跨简繁体重复。官方 dev/test 中出现的材料不进入训练；原 mini 六集合的 296 段全部排除。CMRC 最终测试来自公开 dev 的独立段落，不是官方隐藏测试；DRCD 最终测试来自其官方 test 子集。

材料长度 80～700 字符、中文比例至少 30%；原答案字符跨度必须吻合材料。SFT/评测原答案上限 40 字符，偏好两侧 2～24 字符。训练前还检查真实 tokenizer 和 assistant mask，不以字符长度代替 token 长度。该筛选会改变原始分布，不代表完整原数据集成绩。

## 偏好审核的准确含义

chosen 来自人工 QA；rejected 是同材料另一问题的原答案。每对通过原始来源/跨度核对，并剔除别名或包含关系、长度比例大于 2、粗粒度答案类型捷径、部分复数或含糊问法、答案出现在问题内、边界/不确定性、答案字符高度重合、问题过于相似的候选。阈值及全部规则见 manifest.json 的 review_policy 和 prepare_reading_zh.py。

所有偏好标记 `label_origin=rule_constructed`、`review_status=automated_provenance_span_risk_review_passed`、`human_reviewed=false`。这是自动风险筛查，不证明 rejected 必错，也不是逐条人工语义批准。preference-review.csv 含全部 1664 对训练/验证候选及原材料，人工判断栏为空；复核时复制表格，修改标签后生成新版本。

## 结果报告

分别发布 CMRC/DRCD 和整体指标。主指标是原生文本上的项目自定义 EM/字符 F1；辅助指标预先声明对预测与答案同用 OpenCC t2s，再调用原评分器。主指标保留，辅助分数不是官方修正或官方榜单成绩。当前未产生本扩容版真实 GPU 分数。

操作说明：[一次上云完整流程](../../legacy-docs/14-reading-cloud.md)。

全量原始来源校验、独立重建回执、真实 tokenizer 报告及 AI 材料抽查记录见 [准备结果](../../results/reading-preparation/data-audit.json)、[抽查说明](../../results/reading-preparation/assistant-spot-review.md)。候选规则命中计数允许同一组合命中多项，不作为原数据总体错误率。
