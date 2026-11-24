# 中文真实小数据说明

这是一套**中文抽取式阅读理解起步集**，用于验收数据、模板、SFT→DPO 和独立评测。它不是通用指令能力、安全或数学基准，也不足以证明 DPO 普遍有效。

## 来源与归因

- 原作者与仓库：CMRC2018 authors，[ymcui/cmrc2018](https://github.com/ymcui/cmrc2018)。
- 固定版本：`c0eb1b6ba219847457e6af3180da722bbeb656af`。
- SFT / DPO 训练来源：原始 `squad-style-data/cmrc2018_train.json`。
- 验证及测试来源：原始 `squad-style-data/cmrc2018_dev.json`。这里的 test 是本项目从公开 dev 中隔离的小测试集，**不是官方隐藏测试集**。
- 数据采用上游 CC-BY-SA-4.0；生成目录保存原始 `DATA_LICENSE.txt`、归因和修改说明。许可仅针对这批派生数据，不自动替整个代码仓库选择许可证。
- 修改包括长度/语言/答案跨度过滤、段落分组划分、消息格式转换和答案交换偏好构造。源文件 Git blob 和 SHA256、输出文件 SHA256 均记录在 `manifest.json`。

## 规模与隔离

| 文件 | 条数 | 用途 |
|---|---:|---|
| sft_train.jsonl | 128 | 真实问题及人工标注答案 |
| pref_train.jsonl | 64 | 规则构造的偏好训练对 |
| sft_validation.jsonl | 16 | 训练过程中的监督验证 loss |
| pref_validation.jsonl | 16 | 训练过程中的偏好验证指标 |
| eval_validation.jsonl | 24 | 生成式验证，用于选 checkpoint 和调参 |
| eval_test.jsonl | 48 | 最终一次性报告的小测试集 |

按 NFKC、空白归一化后的**整段材料**计算 group_id；六个文件不共享段落、问题 hash 或 ID。SFT 与 DPO 训练问题也不重叠。移除已筛选 train/dev 中重复的段落；这是精确归一化去重，不是语义近似去重，也不能证明预训练模型从未见过原题。

所有任务使用同一个中文提示：根据给定材料只输出最短答案。只接受人工答案的字符跨度与原文一致的题，避免直接信任损坏标注。材料限制为 80～700 字符，答案最多 60 字符；这会改变分布。训练前还按真实 tokenizer 全量检查 token 长度，超限直接停止，不能把字符上限当作 token 上限。

## 偏好标签到底来自哪里

chosen 是当前题的原始人工答案；rejected 是**同一段材料中另一道题的真实答案**。剔除答案相同、别名重合或彼此包含的对照，优先选择长度接近的一对。保留 rejected_source_question_id、gold_answers 和 `label_method=same_context_answer_swap_v1`。

这是**真实题目 + 人工答案 + 规则构造负例**，不是人工偏好标注、LLM judge 分数或本项目 SFT 的 on-policy 采样。另一题的答案仍可能意外满足当前题，需人工抽检；该数据主要检验阅读理解正确性，不覆盖开放回答偏好。标签没有虚构 delta_score。

正式研究仍需自采样、规则/评委复核和更广泛任务分布。不能把这次小基线等同于计划中的 30k SFT / 8k 偏好主实验。

## 重现

仓库已附小集时先运行 `python scripts/00_validate_data.py --mini_dir data/mini_zh`。要重新构建并对照原文件 hash，使用独立目录：

```bash
python scripts/00_prepare_mini_zh.py --out_dir data/mini_zh_rebuilt
python scripts/00_validate_data.py --mini_dir data/mini_zh_rebuilt
```

准备脚本默认优先调用系统 curl；没有 curl 时使用 urllib。失效的本地代理可通过 `--no_proxy` 显式忽略。已有源缓存时可用 `--offline`；为避免覆盖，不允许在非空输出目录重建，可通过 `--out_dir` 指定新目录，再比较输出 SHA256。

评测使用自定义 normalized EM / character F1，详见 [运行与验收手册](../legacy-docs/10-中文小数据与恢复验收.md)。
