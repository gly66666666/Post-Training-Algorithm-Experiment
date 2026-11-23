# 修复后的中文阅读问答数据库

数据从 5,632 条整理为 5,616 条，其中 2,443 条经过修改。程序核对了答案跨度、记录数、划分隔离和 SQLite 完整性。下方保留原始审计统计。

```json
{
  "by_file": {
    "eval_test.jsonl": 508,
    "eval_validation.jsonl": 256,
    "pref_train.jsonl": 1534,
    "pref_validation.jsonl": 128,
    "sft_train.jsonl": 3062,
    "sft_validation.jsonl": 128
  },
  "checks": {
    "answer_spans": true,
    "count_conservation": true,
    "no_excluded_payload_in_final_samples": true,
    "split_isolation": true,
    "sqlite_integrity": true
  },
  "complete": true,
  "edited_records": 2443,
  "final_records": 5616,
  "gpt_repaired_and_verified": 709,
  "human_records_preserved": 115,
  "original_records": 5632,
  "quarantined_ordinals": [
    2115,
    3766,
    5516
  ],
  "quarantined_records": 3,
  "removed_records": 13,
  "user_excluded": [
    1173,
    1174
  ]
}
```

SQLite 主表 `samples` 保存最终可用数据，`dataset/` 保留原来的六个训练、验证和测试文件。`review_history` 保存修改前的两模型意见和人工记录，`correction_log.jsonl` 记录实际改动。`removed_records` 只记删除项编号和原因。`quarantined_records` 单独保存用户指定隔离的接口拦截项及已有判断，供另行复核。接口拦截按技术状态记录，隔离项排除在训练数据之外。

文字和标点问题优先修订原条目。涉及内容的问题按材料修复，再由 GPT 另行复核。原双模型分数对应修改前的文本。修订涉及材料、问题和参考答案，也用到了历史测试集。独立验收需要另留一组未参与数据修订和模型选型的题目。
