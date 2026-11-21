# 修复后的中文阅读问答数据库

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


SQLite 主表 samples 为最终可用数据；dataset/ 保留原六个训练、验证、测试划分。review_history 保存修改前的两模型意见和人工记录，correction_log.jsonl 保存实际修改。removed_records 只保存删除项编号与原因，不含用户指定敏感记录正文。quarantined_records 是依用户选择隔离的接口拦截项，保留原文和已有判断供另行复核，未计入训练数据，不将技术拒绝伪造为评分0。

修正文字符号时优先保留；实质性问题经过材料约束修复和另一轮 GPT 复核。原双模型分数针对旧文本，不作为修复后双模型复评的成绩。材料、问题和参考答案均有修改，本项目最终测试已参与数据编辑，后续模型选型完成后应另设独立验收集。
