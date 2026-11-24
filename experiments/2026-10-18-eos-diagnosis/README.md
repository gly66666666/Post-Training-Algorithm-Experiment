# 2026-10-18：答案不结束的结构诊断与修复准备

**已经定位到一个可复现的结构约束：旧 LoRA 冻结了聊天 EOS 的输出权重，而它与另外 9 个保留 token 的输出行完全相同。** 真实数据的 EOS 监督逐条检查通过。微型 CPU 实验证明开放 EOS 单行能解除这一约束；真实 1.5B GPU 修复效果尚未测试，不能宣布全部问题已经解决。

## 1．问题与证据边界

10月17日五模型各256题，全部1280条输出用满64 token，整段 EM 为0。SFT 有较多相关或正确答案前缀后持续重复，DPO 没有改善。实际 tokenizer 的训练答案最长含 EOS 34 token、生成验证参考别名最长含 EOS 17 token。因此64足以容纳全部标准答案，增加上限不能替代停止行为诊断。旧完整分数与原始输出保留在[上一轮报告](../2026-10-17-reading-hans-run/README.md)，没有截断、裁剪或改分。

本次未运行真实 1.5B 推理、未租机、未训练真实模型，最终512题未生成/评分。真实权重证据来自275成员完整CRC及逐成员SHA校验过的模型ZIP；只随机读取安全张量头与少量 BF16 行，不加载整个模型、不反序列化 optimizer.pt。

## 2．真实模型的结构检查

| 项目 | 四组模型共同结果 |
|---|---|
| 架构 | Qwen2.5-1.5B Base；输入 embedding 与无偏置输出头共享权重 |
| 聊天结束符 | `<\|im_end\|>`，ID 151645，权重行非零 |
| 与 EOS 完全相同的输出行 | 共10行，包含 EOS 自身 |
| 四组 EOS 行是否变化 | SFT / DPO / lr对照 / 长训对照 SHA 全部相同 |
| EOS 与 im_start 的行 L2 距离 | 0.0000170665075，几乎重合，但并非逐字节相同 |
| 旧 adapter 能否训练 token 行 | trainable_token_indices=null，modules_to_save=null，仅线性 LoRA |
| 特殊/保留区间 | 检查151643至151935，共293行、20种不同BF16行；不把近似相等当作精确相等 |

10个完全相同行的ID：151645、151663、151691、151807、151886、151893、151905、151911、151914、151928。

输出 logit 等于隐藏状态与输出行的内积。无偏置时，10个完全相同的行对任何隐藏状态都产生相等 logits，所以 **P(EOS)≤1/10，单个 EOS 监督位置的负对数似然≥ln(10)=2.302585**。这只是由精确重复行推导的上界/下界，不是实测概率，不是“1/293”的近似推导。

**这个限制并不在数学上禁止 greedy 解码选到 EOS**：并列最大值的处理、其他 token 的 logit、BF16 舍入都可能影响结果。所以本次证据足以证明原训练参数化存在停止类别区分障碍，尚不足以证明它是所有重复、EM=0的唯一原因。真实 EOS 概率、原始生成 token、adapter/merged 推理一致性和修复后的生成质量，已列入上云流程。

## 3．实际标签检查：排除一个常见解释

使用导出的真实 tokenizer、现用模板、TRL 0.22.2 SFTTrainer 的实际 dataset/collator；只分配微型模型，没有模型 forward。对3072条训练和128条验证逐行比较原始模板 token 与实际 input_ids，并核对全部 assistant mask、labels、padding 和 EOS。

| 集合 | 检查条数 | 受监督 token | 受监督 assistant EOS | 结果 |
|---|---:|---:|---:|---|
| 训练 | 3072 | 13409 | 3072 | 每条正确 |
| 验证 | 128 | 504 | 128 | 每条正确 |

未发现本次固定数据/版本链路漏掉 EOS、把用户内容当答案监督或静默截断。旧脚本只检查前两条，现在生产入口会检查全部 train/validation 行；这不排除其他版本、运行环境或未来数据发生问题。

## 4．微型 CPU 因果对照与保存恢复

构造相同初始化的微型 Qwen：40词、16维、单层、共享输出权重，故意让 EOS 与另9行相同。同一合成停止任务、同种子、120个优化器更新；两组唯一处理差异为是否开放 EOS 行。它仅验证停止机制和实现，不能当作中文阅读成绩。

| 组别 | 可训练参数 | gold 后 EOS 概率 | 最终 loss |
|---|---:|---:|---:|
| 仅线性 LoRA | 112 | 3.118512% | 3.469013 |
| LoRA＋EOS 行 | 128 | 99.556774% | 0.004474 |

仅 EOS 行发生变化，其余 embedding 行不变；共享输出头已核对。adapter 重载 logits 最大绝对差 `0.0`；合并并重载差 `9.5367431640625e-07`。另经真实 `01_sft.py` / `train_job` 跑到第2步暂停、恢复到第4步、最终导出检查；已完成目录再次执行不增加训练更新。**这些是微型 CPU 验证，不是本次GPU连续/恢复等价性实验。**

![真实权重结构证据与微型修复对照](../../figures/2026-10-18-eos-diagnosis/eos-diagnosis.png)

## 5．已实现的修复与质量门

- `common.build_lora_config` 显式传递并校验 `trainable_token_indices` / `modules_to_save`，未知配置立即报错。新配置只开放151645；原 LoRA 默认行为保持。
- `chat_contract.check_actual_sft_batch` 从两条粗略检查升级到全量逐行 token、mask、labels、EOS 与 padding 核对。
- `diagnose_reading.py` 提供 ZIP 权重行审计和≤32题 GPU探针，保留32/64/128同题 raw token、逐步EOS概率、gold后EOS概率/排名及重复度。CPU探针只允许微型配置，避免误加载1.5B。
- `start_quality_cloud.sh` 安装/复用一次国内源环境，原模型诊断、一致性门、微型双组对照、正式SFT、两组DPO、统一评测和备份串联。失败跳过依赖阶段，不自动改门槛、不循环训练。
- 微型修复门：训练题整段EM≥90%、自然停止≥95%、非空100%、重复度≤0.2。正式SFT门：32题验证整段EM≥50%，其余相同。它们是预先声明的目标，尚不是1.5B实际结果。
- 达标后才训练两组DPO（lr=1e-6/3e-6，384步），统一6模型×256题评测；DPO降分也如实报告。最终512题留存。

## 6．下一步与复现

优先完成真实GPU小样本验证，观察 EOS 行是否更新、结束概率是否提升，以及完整答案是否自然终止。若小样本能停止但验证答案仍错，应单独优化问答学习率/轮数、答案标注与数据分布；若 micro失败，先检查EOS更新/模板/优化器，不扩充训练规模。若SFT合格而DPO降分，保留SFT并审查规则负例，不依据偏好排序分数宣称提升。

完整命令、失败码、备份和磁盘建议见[一键操作说明](../../legacy-docs/15-quality-diagnosis.md)。源码包从Git提交构建，排除本地未提交文件。结果轻量ZIP不能独立恢复训练，必须保留模型、checkpoint和原SFT起点。建议100GB数据盘；脚本不会自动关机或停止平台计费。

```bash
python scripts/diagnose_reading.py weights --archive /path/reading-models-20261017-102118-cf7c00.zip --output outputs/eos-diagnosis
python tests/check_quality_cpu.py --archive /path/reading-models-20261017-102118-cf7c00.zip --output outputs/eos-diagnosis/cpu-verification.json
python scripts/render_eos_diagnosis.py
bash start_quality_cloud.sh --archive /hy-tmp/reading-models-20261017-102118-cf7c00.zip
```

前两个检查各自不代表GPU生成；真实数据collator复查需给CPU检查追加 `--archive` 且已有同签名完整验证缓存。重建报告默认读取 `outputs/eos-diagnosis/` 两份证据，也可用 `--evidence` / `--cpu` 指向本报告已发布的对应JSON。图中真实结构与微型合成训练明确分栏，不能互换解释。

技术依据：[TRL 0.22.2 SFT](https://huggingface.co/docs/trl/v0.22.2/en/sft_trainer)、[PEFT Trainable Tokens](https://huggingface.co/docs/peft/v0.17.0/en/package_reference/trainable_tokens)。证据文件：`results/2026-10-18-eos-diagnosis/eos-row-audit.json`、`cpu-verification.json`、`eos-row-summary.csv`。
