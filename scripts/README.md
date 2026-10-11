# scripts 使用说明

所有命令在仓库根目录运行。当前已有 6 个 Python 文件；采样、评分、配对和评测尚待开发。

## 1. 无训练依赖的本地检查

```bash
python scripts/00_check_repo.py
```

只需要 Python 标准库。检查语法、玩具数据结构和消融 CSV，并打印字符长度统计；不验证模型、GPU 或答案质量。

## 2. 安装训练依赖后的 API 检查

```bash
python -m pip install -r requirements.train.txt
python -m pip check
python scripts/00_lint_config.py
```

检查 Trainer 构造参数、6 份真实 Config、tokenizer mask API 和 LoRAConfig。warmup_ratio 在不支持该字段的版本中由 common.resolve_warmup 转换，字段过滤不能提前丢弃它。

## 3. GPU 冒烟

```bash
python scripts/00_make_toy.py
python scripts/01_sft.py --config configs/smoke_sft.yaml --merge
python scripts/05_dpo.py --config configs/smoke_dpo.yaml
```

前提为可用的 CUDA 训练环境和模型下载。SFT 的 --merge 为后续 DPO 生成完整模型目录。

验收进程完成、adapter/merged 保存与重新加载、真实 labels 和结束符、DPO 指标与生成行为。不要以固定 loss 或 mask 比例作为唯一判据。现有玩具数据为 500 条 SFT、200 个偏好对，有问题/回答主题不对应；仅用于链路检查。

当前玩具字符统计为 chosen=42.155、rejected=48.155、P(chosen更长)=0.000。长度报告不是 token 统计，不能据此宣称模型质量提升。

## 4. 正式训练

先准备 data/sft_train.jsonl，训练并合并 SFT；再完成采样、评分和配对，准备 data/pref_train.jsonl。

```bash
python scripts/01_sft.py --config configs/sft_base.yaml --merge
python scripts/05_dpo.py --config configs/dpo_beta010.yaml --merge
```

另外两条 DPO 对照配置为 dpo_rpo.yaml、dpo_sigmoid_norm.yaml，分别独立运行和记录。

两入口均支持 --config、--data、--max_samples、--out_dir、--merge。配置文件路径中的 data/model/out_dir 按当前工作目录解析。

## 5. 当前脚本

| 文件 | 职责 |
|---|---|
| 00_check_repo.py | 标准库完整性检查与数据统计 |
| 00_lint_config.py | 真实训练依赖的接口检查 |
| 00_make_toy.py | 固定 seed 生成玩具 JSONL，覆盖同名文件 |
| 01_sft.py | SFT LoRA、首条 mask 检查、adapter/merged 保存 |
| 05_dpo.py | DPO LoRA、参考路径提醒、字符长度报告、checkpoint、保存 |
| common.py | YAML、seed、LoRA、dtype 参数、兼容转换和环境记录 |

参考守卫按路径关键字判断，不能替代权重来源记录；高学习率告警不是必然失败结论。mask 检查早于 Trainer 初始化且只抽首条，需在 GPU 冒烟核对实际训练 batch。

## 6. 待实现

data/build_sft.py、scripts/02_generate.py、03_judge.py、04_build_pairs.py、06_eval_obj.py、07_eval_judge.py，以及正式数据/评测配置。这些文件目前不存在，不应把规划命令当作当前复现入口。
