# 2026-10-15 工程验收记录

本记录验证数据、模板、恢复与评测链路，**不是 1.5B 模型能力实验**。机器可读证据见 [verification.json](2026-10-15-engineering-verification.json)，环境见 [Windows CPU 依赖锁](2026-10-15-windows-cpu.lock.txt)。该锁只用于本轮 Windows CPU 参考验收，不能代替云端 CUDA 环境锁。

| 验收项 | 实际结果 |
|---|---|
| 标准库单元测试 | 19 项通过，覆盖坏数据、泄漏、预测缺失/重复及恢复守卫 |
| API / 依赖 | 8 份 SFT/DPO Config 检查通过，pip check 无冲突 |
| 真实中文数据 | 128 SFT、64 偏好；16 SFT 验证、16 偏好验证、24 生成验证、48 最终测试 |
| 数据重现 | 固定源 Git blob 校验通过；离线重建的六份 JSONL SHA256 与原输出一致 |
| 数据隔离 | 六份数据不共享 ID、完整 prompt hash 或归一化段落 group |
| 真实 Qwen tokenizer | 所有训练/验证数据及两份生成题集通过全量模板与长度检查，多轮检查通过 |
| SFT 恢复 | 微型随机 Qwen + LoRA，连续 4 步与第 2 步中断后恢复至 4 步，adapter 最大参数差异 0.0 |
| DPO 恢复 | 同样条件，adapter 最大参数差异 0.0 |
| 评测 CLI | 微型随机模型的 generate / score / compare 通过；续跑无重复，修改 seed 后拒绝复用缓存 |
| 1.5B GPU 训练、真实能力分数 | 未运行 / 未测 |

## 数据与 tokenizer

来源为 CMRC2018，固定 commit `c0eb1b6ba219847457e6af3180da722bbeb656af`。偏好标签是同段落答案交换的规则构造，不是人工偏好或 on-policy 采样，语义仍需抽检。长度/语言过滤计数为 580，答案过长或跨度无效计数为 433。

Qwen2.5-1.5B tokenizer 固定 revision 为 `8faed761d45a263340a0528343f099c05c9a4323`。实际最大 token 长度：SFT 训练 632、SFT 验证 570、偏好训练 583、偏好验证 564、生成验证输入 591、最终测试输入 608；均低于 1536。生成题集 gold 答案最大分别为 21/34 token，低于固定生成上限 64。assistant 结束符受到监督，user/system 结束符不在 assistant-only 监督区。

## CPU 恢复验证边界

实际依赖为 torch 2.9.0+cpu、Transformers 5.19.0、TRL 1.15.0、PEFT 0.21.2、Datasets 5.1.0、Accelerate 1.15.0。测试使用一层、hidden_size=32 的随机 Qwen 和测试专用字节 tokenizer，seed=42、LoRA dropout=0；测试数据是专门的合成 fixture，不能冒充真实中文训练结果。

Windows 缺少 TRL 1.15 的 Triton 融合实现，因此只在测试子进程用可微 torch LM-head 参考实现替换融合投影/log-softmax；实际 Trainer、LoRA、optimizer、scheduler、RNG、保存/恢复和生产入口控制仍执行。该结果不证明 Linux CUDA 融合内核、BF16、显存或 1.5B 训练已经通过。

生成 CLI 验收也使用随机小模型及两条测试 fixture，其分数仅用于检查评分程序，不写入主研究结果表。下一步按 [验收手册](../legacy-docs/10-中文小数据与恢复验收.md) 在 Linux 单卡环境运行真实中文 pilot，保存质量评测、耗时及费用。
