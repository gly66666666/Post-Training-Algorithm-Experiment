# 脚本使用说明

当前实验的运行、结果和复现见 [项目文档](../docs/README.md)。

所有命令在仓库根运行。CPU 标准库检查、真实 tokenizer 检查、训练执行与模型质量评测分别验收，不能互相替代。

从零安装并正式执行使用仓库根的 `bash start_cloud_cn.sh`，支持国内源和 CUDA 12.4 独立虚拟环境。已有环境时，云端可执行 `bash scripts/run_cloud.sh` 自动完成检查和 SFT 保存/恢复，`--with-dpo` 继续 DPO，`--check-only` 只检查。完整用法与日志位置见 [自动批处理手册](../legacy-docs/12-自动检查与云端批处理.md)。

批处理默认使用清华 PyPI、上海交大 PyTorch cu124、HF-Mirror；分别通过 `--pypi-index`、`--torch-index`、`--hf-endpoint` 覆盖。包含子进程超时/中断清理、空间门槛和已有结果校验；能检测并停止的异常不一定能自动修复，具体边界见手册。

## 1. 数据与轻量检查

仓库已附中文小集；缺少数据时运行准备命令，非空目录不会被覆盖：

```bash
python scripts/00_prepare_mini_zh.py
python scripts/00_validate_data.py --mini_dir data/mini_zh
python scripts/00_check_repo.py
python -m unittest discover -s tests -p 'test_*.py' -v
```

CMRC2018 的 128 条 SFT、64 对规则偏好及独立验证/测试数据见 [数据卡](../data/mini_zh.md)。固定源版本、文件 hash、段落分组与数据许可随小集保存。源缓存和大数据不入 Git。已有缓存可 --offline 重建至新 --out_dir；网络代理失效时可显式 --no_proxy。

外部单文件也能全量检查：

```bash
python scripts/00_validate_data.py --data data/mini_zh/sft_train.jsonl --kind sft
python scripts/00_validate_data.py --data data/mini_zh/pref_train.jsonl --kind preference
```

## 2. 安装依赖后的接口与模板检查

CUDA 12.4 / 驱动 550 的实例可保留平台 PyTorch 2.5.1 镜像，另建虚拟环境并安装 `requirements.train.cu124.txt`；不要与默认训练依赖混装。按 [适配手册](../legacy-docs/11-CUDA12.4镜像适配.md) 安装后，先运行 `python scripts/00_check_cu124.py --require-cuda`。

```bash
python -m pip check
python scripts/00_lint_config.py
python scripts/00_check_template.py --data data/mini_zh/sft_train.jsonl --kind sft
python scripts/00_check_template.py --data data/mini_zh/pref_train.jsonl --kind preference --report outputs/pref-template-check.json
```

接口检查覆盖 12 份 Config；模板检查只需 tokenizer、不加载模型权重。SFT/DPO/生成共用 templates/qwen_chat.jinja，监督 assistant 内容和结束符，EOS=<|im_end|>、pad=<|endoftext|>。未知配置键、无监督或超长数据直接报错。

## 3. 冒烟与中文 pilot

```bash
python scripts/01_sft.py --config configs/smoke_sft.yaml --merge
python scripts/05_dpo.py --config configs/smoke_dpo.yaml --merge

python scripts/01_sft.py --config configs/mini_zh_sft.yaml --merge
python scripts/05_dpo.py --config configs/mini_zh_dpo.yaml --merge
```

前两条使用旧玩具数据，仅验收工程链路。00_make_toy.py 重跑会覆盖同名数据。后两条使用真实中文题目/人工答案与规则负例，不能代表通用能力或人工偏好研究结果。

两入口共用全量结构/token 预检、manifest、单进程约束和恢复守卫；SFT 初始化后额外检查实际 collator labels。adapter 和 merged 均保存 tokenizer；--merge 生成后续默认所需的完整权重。

## 4. 断点恢复

```bash
python scripts/01_sft.py --config configs/mini_zh_sft.yaml --resume_from_checkpoint latest --merge
python scripts/05_dpo.py --config configs/mini_zh_dpo.yaml --resume_from_checkpoint latest --merge
```

也可给明确的 checkpoint 路径。必须有权重、optimizer、scheduler、RNG、Trainer 状态与 manifest；数据、模板、模型、依赖和最终训练参数应一致。latest 按步数选择，遇到不完整保存会报错。不能用 adapter 代替完整 checkpoint。

--stop_after_steps 可在绝对优化器步数处保存后停止，用于与 --max_steps 配合验证恢复。总步数保持不变，示例见 [验收手册](../legacy-docs/10-中文小数据与恢复验收.md)。可选的 tests/run_cpu_integration.py 用真实 Trainer、微型随机模型和 CPU 参考 LM-head 比较连续/恢复参数，不测试 GPU 融合内核。

## 5. 独立生成评测

06_eval_mini.py 提供 generate、score、compare。生成支持 --resume 并核对数据/模型/模板/解码元数据；score/compare 只用标准库，拒绝缺失、重复或未知预测 ID。

```bash
python scripts/06_eval_mini.py generate --model outputs/sft-mini-zh/merged --data data/mini_zh/eval_validation.jsonl --output outputs/eval/sft-val.jsonl
python scripts/06_eval_mini.py score --data data/mini_zh/eval_validation.jsonl --predictions outputs/eval/sft-val.jsonl --output outputs/eval/sft-val-scores.json
```

先用 24 题生成验证调参，再对另行隔离的 48 题报告最终测试。固定 greedy、max_new_tokens=64，报告自定义 normalized EM/字符 F1、结束原因及按段落分组的置信区间。该 scorer 不是官方 CMRC 实现，也不是 LLM judge 胜率。

## 6. 文件职责

| 文件 | 职责 |
|---|---|
| 00_check_repo.py | 语法、玩具数据、中文小集 hash/隔离、CSV |
| run_cloud.sh / run_cloud_pipeline.py | 一键检查、SFT/DPO 暂停恢复、已完成结果校验、分步日志 |
| cloud_checks.py | 固定 pilot 输出/依赖路径，以及分片、导出 adapter 与最终检查点参数核对 |
| 00_lint_config.py | 真实训练库接口及 8 份配置检查 |
| 00_check_cu124.py | CUDA 12.4 方案的固定版本、导入及可选 GPU BF16 检查 |
| 00_make_toy.py | 固定 seed 玩具生成器，覆盖同名文件 |
| 00_prepare_mini_zh.py | 固定来源下载、过滤、隔离、规则配对和 manifest |
| 00_validate_data.py | 任意 JSONL 或整套中文小集校验 |
| 00_check_template.py | tokenizer-only 全量监督/长度检查 |
| 01_sft.py / 05_dpo.py | 训练、恢复、状态与导出 |
| 06_eval_mini.py | 生成、评分、配对差值和逐题续跑 |
| data_contracts.py | 标准库结构契约、hash、分组隔离 |
| chat_contract.py | 显式模板、EOS/pad、监督与实际 batch |
| dpo_compat.py | 保持两套 TRL 的 DPO token 一致，拒绝旧版不支持的消融 |
| training_setup.py | 共享 CLI、数据/模板预检、最终参数及模型来源 |
| training_runtime.py | manifest、checkpoint 完整性、恢复与保存回调 |
| common.py | YAML、seed、LoRA、dtype、warmup、环境 |
| prepare_gpu_pilot_evidence.py | 原始 ZIP 的全量 CRC、路径审查、小型证据整理与安全张量统计；不加载 pickle |
| analyze_gpu_pilot.py | 读取公开证据重构恢复前后统计，生成 7 组图、JSON/CSV、中文 Markdown 与离线 HTML |

## 7. 主实验仍待实现的部分

data/build_sft.py、自采样 02_generate.py、03_judge.py、04_build_pairs.py、通用客观基准 06_eval_obj.py、主观 07_eval_judge.py 当前不存在。中文小集与 mini scorer 不等于这些完整主实验功能。正式 sft_base / dpo_* 配置仍需各自的正式数据。

## 8. 本轮真实 GPU 结果与报告重建

[2026-10-16 单卡实验报告](../experiments/2026-10-16-gpu-pilot/README.md) 已发布。工程训练与恢复完成，Base/SFT/DPO 的生成质量尚未评测。使用独立 CPU 分析环境即可重建：

```bash
python -m pip install -r requirements.analysis.txt
python scripts/analyze_gpu_pilot.py
```

小型证据已在 `experiments/2026-10-16-gpu-pilot/evidence/`，图表与汇总分别写入同名的 `figures/` 和 `results/` 子目录。原始权重、环境、完整检查点和压缩包不进入 Git。若需要从原 ZIP 重建证据，先确认文件下载结束，再运行 `python scripts/prepare_gpu_pilot_evidence.py /path/to/backup.zip --output experiments/2026-10-16-gpu-pilot/evidence`；会完整读取备份进行 CRC，耗时取决于磁盘速度。

## 9. 下一次完整服务器会话

先阅读 [明早操作手册](../legacy-docs/13-next-session.md)。`bash start_next_session.sh --check-only` 只做离线检查，`bash start_next_session.sh --plan-only` 打印计划；默认实际入口 `bash start_next_session.sh` 一次运行评测、四组 DPO 训练、七模型对照、训练集候选采样和快速备份。旧模型/环境/缓存可显式复用，或通过 `--archive` 精确恢复原 merged 文件。最终测试默认不执行。

| 新文件 | 职责 |
|---|---|
| prepare_next_session.py | 296 条来源/答案位置/摘要核验，80 对审阅表，两组等量数据对照，小源码包 |
| run_next_session.py | 单次环境准备、任务顺序、会话时限、日志、恢复、报告与备份 |
| eval_suite.py | 三模型/七模型同条件生成、缓存契约、主/辅助评分、配对比较、CSV/图表/HTML |
| observed_entry.py / experiment_telemetry.py | 原生产入口的可选观察层；实际训练行数/步数/token、分段 loss、进程峰值与来源记录 |
| build_preference_candidates.py | 训练集逐题固定 seed 采样，断点续跑，产生待审候选，不自动生成获批偏好标签 |
| report_next_session.py | 实际训练与生成证据的统一中文报告、训练对照图、阶段耗时和机器汇总 |
| restore_experiment.py | 只恢复两份原始 merged，审查 ZIP 路径、清单、CRC，保留冲突文件 |
| backup_run.py | 默认快速小结果 ZIP；显式选择目录时保留完整恢复状态 |
| tests/check_next_session_cpu.py | 真实 Trainer + 微型随机 CPU 模型，验证观察、恢复、生成、缓存、采样；不代表 1.5B 质量 |

已发布的 2026-10-16 报告继续使用原始训练来源摘要；新增观察层没有改写原 SFT/DPO 核心入口或历史证据。新实验使用独立目录和配置。
