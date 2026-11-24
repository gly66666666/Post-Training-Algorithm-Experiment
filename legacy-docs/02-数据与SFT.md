# 02 · 数据与 SFT

> 状态说明：真实数据清洗与构建尚未实现，以下是设计与历史代码片段。版本、超参数和命令以根 README、configs 和 scripts 为准；质量判断需要实际数据与独立评测。

## 1. 模型选型与对照组设计

| 角色 | 模型 | 作用 |
|---|---|---|
| 主实验基座 | **Qwen2.5-1.5B-Base** | SFT 增量可见 —— 这是你所有 delta 的起点 |
| 对照 | Qwen2.5-1.5B-Instruct | 说明"你做的 SFT 相对工业级 SFT 差在哪"，也是 self-judge 时的钳制对照 |
| 规格 scaling（可选） | Qwen2.5-3B / Qwen3-1.7B | 验证"现象是否随规模变化"，只跑 1 组，别铺开 |

**为什么坚持用 Base 而非直接拿 Instruct 做 DPO**：用 Instruct 当起点，SFT 这一步的贡献会被吞掉，"SFT→DPO" 变成只有 "DPO"，项目的新闻价值腰斩。直接用 Base 才能讲清 "SFT 注入了什么、DPO 又移动了什么"。

## 2. 数据集候选（用时请核对最新版本与许可证）

**英文 / 通用能力**
| 数据集 | 量级 | 特点 |
|---|---|---|
| `HuggingFaceTB/smoltalk`（及新版 smoltalk2） | ~1M | 质量高、任务多样、体积小，适合当主力 |
| `allenai/tulu-3-sft-mixture` | 939k | Tülu 3 的 SFT 混合集，recipe 公开，**照它的配比抄最稳** |
| `teknium/OpenHermes-2.5` | 1M | 合成数据，指令多样性好 |

**中文（一定要有，中文是差异化）**
| 数据集 | 特点 |
|---|---|
| `YeungNLP/firefly-train-1.1M` | 中文多任务指令，覆盖广 |
| `BAAI/COIG` / `BAAI/COIG-PC-Lite` | 含考试题、人类价值观对齐、反事实纠正 |
| `BAAI/IndustryInstruction` | 行业任务指令（偏应用） |
| `BAAI/Infinity-Instruct` | 大规模中英混合 |

**可直接做偏好对的现成集合（用作外部对照，别全用）**
- `HuggingFaceH4/ultrafeedback-binarized-preferences-cleaned` 系列
- `PKU-Alignment/BeaverTails`（带 harmful/harmless 标签，难造 pivoted pairs 的安全底座）

> 现实警告：**现成偏好数据 ≠ 你自己模型分布上的偏好数据**。直接拿 ultrafeedback 训你的 1.5B，会撞上严重 off-policy 问题（那些 chosen 来自 70B 模型），训出来大概率变差。**这部分一定要做成一条消融：off-policy 公开偏好集 vs 自建 on-policy 偏好集**——这是本项目最有说服力的对照组之一。

## 3. 规模与配比建议

**总量 20k–40k 条**（不要用百万级，1.5B 吃不下也跑不完，且边际收益在几万条后急剧下降）。

| 类别 | 占比 | 备注 |
|---|---|---|
| 通用开放问答/写作 | 45% | 中英各半偏中 |
| 推理/数学（含 CoT） | 20% | 一定要有 CoT，否则 DPO 阶段属性太弱 |
| 硬指令遵循（格式/约束） | 15% | 直接给 IFEval 的收益 |
| 代码 | 10% | 可做规则验证 |
| 安全/拒答 | 10% | 用 BeaverTails / 自建 harmful prompt 的拒答答案 |

配比本身建议做一条消融（"同样 20k，均匀配比 vs 推理加权"）。

## 4. 必做：数据清洗与去污（面试官盯这点）

1. **精确去重 + prompt 去重**：对 prompt 做 normalized hash；再用 MinHash 或 5-gram Jaccard >0.8 聚簇去重。
2. **去污（decontamination）**：对所有评测集（IFEval prompts / GSM8K test / HumanEval）做 **13-gram 重叠检测**，命中即删。**不做这步，评测数字就是假的，而这是最容易被面试官一枪打死的地方。**
3. **长度分布裁剪**：剔除 >2048 token 的样本（或按类别设不同上限），保留长尾 2% 单独看是否值得 long-context。
4. **语言/乱码过滤**：中文类检查中文字符占比；过滤 ASCII art / 无法解码内容。
5. **答案质量底线**：过滤"I'm sorry, as an AI"、纯拒答（除非在 safety 类里）、被截断的（无 EOS）。

**产出**：写一份 `docs/data-card.md`，把"源 → 过滤规则 → 剩多少 → 最终配比"做成表格。这张表单独就有含金量。

## 5. Chat Template 一致性（最常见的低级 bug）

**唯一正确做法**：训练、采样、评测三处都用 `tokenizer.apply_chat_template(...)`，**禁止手拼 ChatML 字符串**。

```python
# ✅ 推荐：用 messages 结构喂给 TRL，让它内部套模板
sample = {
    "messages": [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user},
        {"role": "assistant", "content": assistant},
    ]
}
```

常见事故：
- 训练时手拼了 `<|im_start|>`，推理时用了 `apply_chat_template` → 分布错位，效果莫名地差 5–10 个点。
- system prompt 训练时随机替换/随机丢弃，评测时却固定一个 → 不一致。**建议：训练集里 30% 样本带 system prompt，评测时固定一个，并在报告里写清楚这个不一致是已知的。**
- multi-turn 数据里，history 的 assistant turn 是否参与 loss 必须明确。`assistant_only_loss` 可覆盖模板标记的多个 assistant turn，并不自动限定最后一轮；如果只监督最后一轮，需要额外的数据或 mask 处理，当前未实现。

## 6. 为什么 loss 只算 assistant token（算法点 ①）

**标准答案（四条理由，按重要性排序）**：

1. **学习目标是条件分布 `p(y|x)`，不是联合分布 `p(x,y)`。** SFT 的 MLE 目标是最大化 `log p(y|x)`；把 prompt 也算进 loss，等于同时在做语言建模 `p(x)` —— 让模型去拟合"用户会怎么提问"，这部分梯度对指令跟随是**噪声**，在数据少时尤其有害。
2. **prompt 相对 response 往往很长（system+RAG上下文），不 mask 会淹没监督信号。** 尤其在长上下文场景，response 的有效梯度被稀释，导致"训了跟没训一样"。
3. **它是免费的正则化。** 只在 assistant token 上算梯度，等价于减少了对"输入分布记忆"的优化压力，降低过拟合。
4. **与推理时的一致性**：推理时 prompt 由用户给、不由模型生成，把它纳入 loss 在因果上就是错的。

**反方证据（说出来显得你读过文献）**：
> 《Instruction Tuning With Loss Over Instructions》(Shi et al., 2024) 发现：**当指令数据多样性低、样本数少（< 数万）时，把 instruction 也纳入 loss 反而有帮助**——因为这时 `p(x)` 的额外监督信号相当于给低资源数据加了 augmentation。当数据量足够、多样性高时优势消失甚至反转。

**所以这条要做成一条廉价消融**（见 `docs/06` 的 `masking` 组）：`completion_only_loss=True` vs `False`，在 5k 小数据和 30k 全量下各跑一次，验证这篇论文的结论。**用 30 分钟实验成本换一个"我复现过一篇论文"的谈资，性价比极高。**

## 7. 工程自检清单（训练前必须逐项勾）

- [ ] 随机抽 1 条样本，把 `labels` 打出来，`labels==-100` 的部分**肉眼对齐**回文本，确认覆盖到 `<|im_start|>assistant` 的**内容开始处**（不是更早也不是更晚）。
- [ ] 统计全量 ratio `num_supervised_tokens / num_total_tokens`，正常应落在 0.3–0.6。偏离太多说明模板或 mask 有问题。
- [ ] 确认 `eos_token`（Qwen 是 `<|endoftext|>` / `<|im_end|>`）被追加且参与 loss —— 否则模型学不会停。
- [ ] 确认 padding token 的 label 是 -100，且用了 attention_mask 屏蔽。
- [ ] 确认 `tokenizer.pad_token` 已设置（Qwen 默认 pad_token 可能为 None，用 eos 顶替）。
- [ ] 冒烟阶段（500 条）loss 必须从 ~2.x 降到 ~1.2 以下，**且输出不再是无限复读**。

## 8. 超参基线（TRL 1.15，Qwen2.5-1.5B）

```yaml
# configs/sft_base.yaml
model: Qwen/Qwen2.5-1.5B
output_dir: outputs/sft-main

peft:
  r: 16                      # 主 r=16，消融组含 r=32
  lora_alpha: 32             # 通常 alpha = 2*r
  lora_dropout: 0.05
  target_modules: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]  # 全 linear
  bias: none
  task_type: CAUSAL_LM

sft:
  packing: false             # 第一版别开 packing，保证 mask 可控；熟练后换 padding_free 提速
  max_length: 2048
  assistant_only_loss: true  # conversational 格式；或 prompt-completion 格式用 completion_only_loss
  dataset_num_proc: 16

train:
  bf16: true
  per_device_train_batch_size: 8
  gradient_accumulation_steps: 8      # effective batch = 64
  num_train_epochs: 2                 # 2~3 轮，>3 明显退化
  learning_rate: 1.0e-4               # LoRA 常规区间 1e-4~2e-4
  lr_scheduler_type: cosine
  warmup_ratio: 0.03            # transformers v5 已移除该字段，由 common.resolve_warmup 换算成 warmup_steps
  weight_decay: 0.0
  logging_steps: 10
  save_steps: 0.25                    # ← 存 0.25 epoch 粒度（save_strategy: epoch + save_total_limit）
  gradient_checkpointing: true
  report_to: [swanlab]
  seed: 42                            # ← 固定，且最终报告跑 2~3 seed
```

**关于 LoRA r 的选择（面试常问）**：
- r=16/32 是性价比甜点区。r 越大越接近全参，**但也越容易在 DPO 阶段把 chosen/rejected 的 KL 拉飞**（因为 DPO 的 ref 约束在 LoRA 空间的语义其实更弱）。
- `target_modules` 只选 attention 的话省显存但**能力提升有限**；MLP 层对知识/风格改变影响大，做偏好学习时建议全选。
- **务必看清学到的是"风格"还是"能力"**：你的实验大概率会显示 DPO 主要改变了表层风格而非推理能力，这本身就是要报告的结论。

## 9. TRL 1.15 最小可跑骨架

```python
# scripts/01_sft.py
from datasets import load_dataset
from trl import SFTTrainer, SFTConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig

model_path = "Qwen/Qwen2.5-1.5B"
tok = AutoTokenizer.from_pretrained(model_path)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

model = AutoModelForCausalLM.from_pretrained(model_path, dtype="bfloat16")  # 注意：v5 起用 dtype 而非 torch_dtype

peft_cfg = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
)

trainer = SFTTrainer(
    model=model,
    args=SFTConfig(
        output_dir="outputs/sft-main",
        max_length=2048,
        packing=False,
        assistant_only_loss=True,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=8,
        num_train_epochs=2,
        learning_rate=1e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=10,
        save_strategy="epoch",
        seed=42,
    ),
    train_dataset=load_dataset("json", data_files="data/sft_train.jsonl", split="train"),
    peft_config=peft_cfg,
    processing_class=tok,
)
trainer.train()
trainer.save_model("outputs/sft-main/adapter")     # adapter 很小，方便穿梭于两套环境
# 评测前再 merge：model.merge_and_unload()
```

> **注意**：TRL 1.x 里 `SFTTrainer` 用 `processing_class` 传 tokenizer（旧的 `tokenizer=` 已弃用），保存后 **adapter 与 base 分离**。做 vLLM 采样时建议 `merge_and_unload()` 导出完整模型目录给 vLLM 用（vLLM 虽支持 LoRA 热插拔，但多 adapter 切换的坑不少，先别图省那个事）。

## 10. SFT 阶段常见事故与定位

| 现象 | 大概率原因 | 处理 |
|---|---|---|
| loss 一开始就 0.1 且几乎不动 | **labels 全 -100 或反之全算 loss** | 回到自检清单第 1、2 条 |
| loss 降但输出复读/停不下来 | 未训 EOS / max_length 截断后丢了 EOS | 检查 EOS 是否在 label 里 |
| 中文回答变成中英夹杂 | 数据集中英文配比失衡或 tokenizer 切分问题 | 检查中文样本占比与过滤规则 |
| 通用能力崩了（灾难性遗忘） | lr 太高 / epoch 太多 / 数据单一 | lr 减半、加 5–10% 通用预训练文本做 replay |
| 训练完不会遵循对话格式 | 模板不一致，见第 5 节 | 统一 `apply_chat_template` |
