# EOS 诊断与质量门验收（2026-10-18）

本次交付将真实模型结构证据、真实数据检查、微型 CPU 回归与尚待运行的 GPU 实验分别记录。

| 检查 | 实际范围与结果 |
|---|---|
| 真实权重身份 | 使用既有275成员全CRC/逐成员SHA验证缓存；四组merged SHA与上一轮身份契约相符 |
| EOS结构 | 四组相同EOS行SHA；每组10个完全相等输出行，P(EOS)上界0.1；无大模型分配 |
| 真实标签 | 3072训练＋128验证，真实tokenizer/TRL collator逐行通过；3200个assistant EOS正确监督 |
| 微型学习对照 | 16维、40词、单层Qwen，120更新；线性LoRA EOS概率0.0311851，对照开放EOS行0.995568 |
| 微型权重导出 | 仅EOS embedding行改变；adapter重载logits最大差0；merge重载最大差9.53674e-7；绑定输出头保持 |
| 生产入口 | 实际01_sft.py第2步暂停，恢复至第4步；最终adapter/checkpoint一致性与merged格式/EOS检查通过；完成后重跑不增加更新 |
| 诊断探针 | 两条微型CPU样本，2/4-token原始序列与EOS概率实际生成；adapter/merged原始序列100%相同，首步EOS概率差0 |
| 失败分支 | 单元验证micro失败不调用正式SFT，SFT失败不调用DPO/统一评测；错误stop标记、空答案、重复前缀、隐藏保留token均不能误通过 |
| 实际失败备份 | 在Windows触发禁止运行云端GPU流程的分支，退出3；保存错误报告和轻量结果ZIP，ZIP CRC通过，无环境安装/真实训练 |
| 离线发布检查 | 干净Git暂存导出中运行全套132项标准库测试；Windows跳过1项Linux /proc/进程组专属检查；新增15项质量门测试通过 |
| 一键入口 | bash语法、plan-only及实际check-only通过；离线检查写独立offline-checks目录，不覆盖正式状态 |
| 报告与图 | 中文Markdown、HTML内嵌PNG、PNG/SVG、JSON/CSV；PNG布局已目视检查，SVG无行末空白 |
| 发布边界 | 只提交本次诊断相关文件；已有未提交下载工具及其.gitignore/00_check_repo/prepare_next_session修改保留；模型/ZIP/checkpoint不进Git |

**未执行：真实1.5B EOS概率/32-64-128对照、真实GPU adapter/merged推理一致性、真实GPU EOS行修复、正式修复SFT、两组新DPO和新256题评测。** 最终512题未生成或评分。上云脚本已准备这些步骤，质量门阈值是未来验收目标，不能当作已经取得的分数。

CPU训练环境为既有Torch 2.6.0+cpu、Transformers 4.56.2、TRL 0.22.2、PEFT 0.17.1；不安装真实GPU模型环境。详细机器可读证据见本目录对应results下的 `cpu-verification.json`、`eos-row-audit.json`。

复验：

```bash
python scripts/00_check_repo.py
python -m unittest discover -s tests -p 'test_*.py' -v
bash -n start_quality_cloud.sh
bash start_quality_cloud.sh --plan-only
python scripts/run_quality_session.py --check-only
```

微型CPU集成另用固定训练依赖环境运行 `tests/check_quality_cpu.py`；其真实数据collator复查需要已验证模型备份和本机同签名验证缓存。真实GPU验证需Linux CUDA服务器，详见[操作说明](../../legacy-docs/15-quality-diagnosis.md)。
