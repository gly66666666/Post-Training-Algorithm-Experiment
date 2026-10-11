# 04 · DPO：推导、配置、失效分析

> 状态说明：本文的退化现象是研究假设，尚未由本项目实验验证。训练偏好准确率、β 或概率曲线不能单独判定能力改善或必然失败；实际接口、路径和超参数以根 README、configs 和安装源码为准。

> 这是整个项目的核心文档。面试官问的所有"算法点"都应该在这里能找到答案。

---

## 一、完整推导（必须能手推，面试大概率现场推）

### Step 1 · RLHF 目标

$$
\max_{\pi}\ \mathbb{E}_{x\sim\mathcal{D},\,y\sim\pi(y|x)}\big[r(x,y)\big]\;-\;\beta\,\mathbb{D}_{\mathrm{KL}}\big(\pi(y|x)\,\|\,\pi_{\mathrm{ref}}(y|x)\big)
$$

其中 $\pi_{\mathrm{ref}}$ 通常是 **$\pi_{\mathrm{SFT}}$**（不是预训练基座！见第六节）。$\beta$ 控制偏离惩罚强度。

### Step 2 · 闭式最优解

把 KL 展开，对 $\pi(y|x)$ 做带约束优化（$\sum_y \pi(y|x)=1$），可得：

$$
\pi_r(y|x)=\frac{1}{Z(x)}\,\pi_{\mathrm{ref}}(y|x)\,\exp\!\Big(\frac{r(x,y)}{\beta}\Big),
\qquad
Z(x)=\sum_{y}\pi_{\mathrm{ref}}(y|x)\exp\!\Big(\frac{r(x,y)}{\beta}\Big)
$$

**这个式子是整个 RLHF 的枢纽**：最优策略 = 参考策略按 $\exp(r/\beta)$ 重新加权。

### Step 3 · 反解 reward（DPO 的关键一步）

对上式取对数并整理：

$$
r(x,y)=\beta\log\frac{\pi_r(y|x)}{\pi_{\mathrm{ref}}(y|x)}+\beta\log Z(x)
$$

**任何 reward 都可以用最优策略与参考策略的对数比表示。**

### Step 4 · 代入 Bradley-Terry 偏好模型

$$
p(y_w\succ y_l\,|\,x)=\sigma\big(r(x,y_w)-r(x,y_l)\big)
$$

把 Step 3 代入 —— **$\beta\log Z(x)$ 这一项在两项相减时被消掉**（这是全推导最漂亮的一步）。于是：

$$
p(y_w\succ y_l|x)=\sigma\!\left(\beta\log\frac{\pi(y_w|x)}{\pi_{\mathrm{ref}}(y_w|x)}-\beta\log\frac{\pi(y_l|x)}{\pi_{\mathrm{ref}}(y_l|x)}\right)
$$

配分函数 $Z(x)$ 无法计算（需对所有输出求和），但**在偏好建模里根本不需要它**。

### Step 5 · 极大似然 → DPO 损失

用参数化策略 $\pi_\theta$ 代替 $\pi$，做负对数似然：

$$
\mathcal{L}_{\mathrm{DPO}}=-\mathbb{E}_{(x,y_w,y_l)}\left[\log\sigma\!\left(\beta\log\frac{\pi_\theta(y_w|x)}{\pi_{\mathrm{ref}}(y_w|x)}-\beta\log\frac{\pi_\theta(y_l|x)}{\pi_{\mathrm{ref}}(y_l|x)}\right)\right]
$$

定义隐式奖励 $\hat r(x,y)=\beta\log\frac{\pi_\theta(y|x)}{\pi_{\mathrm{ref}}(y|x)}$，损失就是 $-\log\sigma\big(\hat r_w-\hat r_l\big)$。

### Step 6 · 梯度（这一条最能体现你真的懂）

令 $\Delta=\beta\big(\log\pi_\theta(y_w)-\log\pi_{\mathrm{ref}}(y_w)-\log\pi_\theta(y_l)+\log\pi_{\mathrm{ref}}(y_l)\big)$，则

$$
\nabla_\theta\mathcal{L}_{\mathrm{DPO}}=-\beta\,\mathbb{E}\Big[\underbrace{\sigma(-\Delta)}_{\text{自适应权重}}\big(\nabla_\theta\log\pi_\theta(y_w|x)-\nabla_\theta\log\pi_\theta(y_l|x)\big)\Big]
$$

**三个可直接讲的结论**：
1. 梯度 = **推高 chosen 的对数概率 + 压低 rejected 的对数概率**，方向直觉清晰。
2. 权重 $\sigma(-\Delta)$：当模型**当前已经把 rejected 排得比 chosen 高**（$\Delta\ll0$）时，权重接近 1，梯度大；当模型已经排对时（$\Delta\gg0$），权重趋近 0，梯度几乎消失。**所以 DPO 自带类似 focal loss 的样本加权机制** —— 这是一条很好的延伸回答。
3. $\pi_{\mathrm{ref}}$ **不参与梯度**，可以冻结、甚至可以离线预计算（对应 TRL 的 `precompute_ref_log_probs`）。

---

## 二、你要能回答的三个"陷阱题"

**Q：隐式奖励 $\hat r$ 有绝对值意义吗？**
A：没有。推导中 $\beta\log Z(x)$ 被消去，说明**只有同一个 prompt 下不同回答之间的差值可辨识**。所以：
- 不能用 $\hat r$ 跨 prompt 比较（"这条回复得 8 分"这种说法没有意义）；
- 但作为**同一 prompt 下多个候选的排序器**是合法的（这也是"用 DPO 后的模型做 rejection sampling"可行的原因）。

**Q：$\beta$ 到底控制什么？**
A：$\beta$ 是 KL 惩罚系数 $\Leftrightarrow$ 允许策略偏离 $\pi_{\mathrm{ref}}$ 的程度。
- $\beta\downarrow$：约束弱 → 敢大幅移动 → 偏好拟合更狠，但极易**触碰到退化** ——  reward hacking、多样性崩塌、长度爆炸。
- $\beta\uparrow$：约束强 → 更新保守 → 偏好学不动，DPO 几乎无效。
- 社区默认值 $\beta=0.1$（对应**全参**微调）。

> ⚠️ **一个很少有人提的坑**：由 Step 6 可见梯度幅值正比于 $\beta$。所以"轻量改变 β"同时改变了**目标分布**和**有效步长**。严格的 β 消融应该说明这一点，甚至可以补一组"$\beta$ 加倍 + lr 减半"的对照，验证两者是否近似等价。**讲出这一点，面试官就知道你是真跑过而不是背博客。**

**Q：DPO 完全不需要 reward model，那它和 RLHF 的区别？**
A：DPO 把"训练 RM + 在线 RL 优化"压缩成"一步监督学习"，代价是**假设偏好数据近似来自最优策略所在的分布**，并且丢掉了主动探索（exploration）能力。这正是后续 online / iterative DPO、GRPO 这类在线偏好优化算法兴起的动机。

---

## 三、训练配置（含最容易出错的一处）

### 🔴 头号坑：reference 模型必须是 $\pi_{\mathrm{SFT}}$

很多人**（包括不少开源教程）这么干**：`policy = base + SFT-LoRA`，然后靠"关闭 adapter"得到 ref —— 但关闭 adapter 得到的是 **pretrained base**，不是 $\pi_{\mathrm{SFT}}$！这样隐式奖励的基准就错了。

**正确做法**：

```bash
# 1) 先把 SFT adapter 合并成一个独立权重目录
python -c "from peft import PeftModel; ...; m.merge_and_unload().save_pretrained('outputs/sft-merged')"
# 2) 以 sft-merged 为基座，新建一个全新的 DPO LoRA adapter 训练
#    此时 ref = 关闭这个新 adapter = π_SFT ✓
```

**在 TRL 里**：`ref_model=None` 时，trainer 用"训练开始前的策略快照"作 ref；配合 LoRA 会用 adapter-disabled 的方式取 ref（不额外占一份权重显存）。只要策略起点是合并好的 $\pi_{\mathrm{SFT}}$，`ref_model=None` 就自动等价正确。

### 推荐基线

```yaml
# configs/dpo_beta010.yaml
model: outputs/sft-merged          # ← π_SFT，已合并
ref_model: null                    # ← 自动 = π_SFT
beta: 0.1
loss_type: [sigmoid]               # TRL 1.15：loss_type 是 list
loss_weights: [1.0]

learning_rate: 5e-6                # LoRA-DPO 常用 5e-6 ~ 2e-5
num_train_epochs: 1                # ★ DPO 几乎从不训超过 1 轮
lr_scheduler_type: cosine
warmup_ratio: 0.1               # transformers v5 已移除该字段，由 common.resolve_warmup 换算
per_device_train_batch_size: 4
gradient_accumulation_steps: 8     # effective batch = 32
max_length: 1024                 # TRL 1.15 只有 max_length（max_prompt_length 已移除）
truncation_mode: keep_start
bf16: true
gradient_checkpointing: true
precompute_ref_log_probs: true     # ref 冻结 → 离线预计算，省时省显存
logging_steps: 10
seed: 42
```

**⚠️ 学习率量级**：DPO 的 lr 通常比 SFT 小 **1–2 个数量级**（SFT-LoRA 用 1e-4，DPO-LoRA 用 5e-6）。**用 SFT 的 lr 跑 DPO 是新手最常见的"DPO 让模型变傻"的真因** —— 建议把它做成一条消融（`lr: 1e-4 vs 5e-6`），亲自看灾难怎么发生，很有说服力。

### TRL 1.15 里几个值得用的开关（已对着 1.15 源码核实）

| 参数 | 值 | 用途 |
|---|---|---|
| `beta` | 0.05 / 0.1 / 0.3 / 0.5 | 主消融轴 |
| `loss_type` | `["sigmoid"]` 默认 | 标准 DPO |
| `loss_type=["sigmoid","sft"]` + `loss_weights=[1.0, 0.1]` | **RPO / DPO+NLL** | 对抗"chosen logp 下降"，源码里 `"sft"` = 对 chosen 做 per-token NLL |
| `loss_type=["sigmoid_norm"]` | 长度归一化 implicit reward | 对抗长度偏置（近似 SimPO 思路） |
| `loss_type=["robust"]` + `label_smoothing=0.1` | 噪声鲁棒性对照 | 需核对安装源码；本地 1.15 的标准 sigmoid 分支不读取 label_smoothing，不能只改该字段 |
| `ld_alpha` ∈ [0,1] | LD-DPO | 对超出共同长度的那部分 token 降权，抗啰嗦 |
| `use_weighting=True` | WPO 风格加权 | 降低被丢弃样本带来的偏差 |
| `precompute_ref_log_probs=True` | — | 省钱省显存，强烈建议开 |
| `f_divergence_type` | `reverse_kl`(默认)/`forward_kl`/`js_divergence`/`alpha_divergence` | f-DPO 变体，做 P2 消融很好玩 |
| `padding_free=True` | — | 提速；可与 `bf16` 并用 |

> 注意：网上大量教程里的 `rpo_alpha` 在 TRL 1.x 已不存在 —— 现在的多损失是通过 `loss_type` **列表** + `loss_weights` 组合实现的（`sigmoid` 之外的每一路都有自己的权重）。**面试时说出这个版本差异，是很强的"我天天在用"的信号。**

---

## 四、训练时要盯的 5 条曲线

| 指标 | 期望 | 报警含义 |
|---|---|---|
| `loss` | 平稳下降 | 反弹 → lr 太大 / 数据噪声极大 |
| `rewards/accuracies` | 缓慢升到 0.6–0.85 | **几百步内冲到 >0.95 → 立刻停止，这是过拟合/ hacking 的典型信号** |
| `rewards/margins` | 缓慢上升 | 暴涨 + 下游变差 = 过度优化 |
| `logps/chosen` | 基本持平或微升 | **明显下降 = 危险**（见失效模式 4） |
| `logps/rejected` | 明显下降 | 若 chosen 也同步下降 → 模型在"整体逃离自身分布" |

**把这五张图并排放进 README**，比放一堆 win rate 数字都管用。

### Checkpoint 选择（别用最后一个）

- 每 0.25 epoch 存一个 adapter（LoRA adapter 只有几十 MB，成本近乎为零，**没有任何理由不密集存**）。
- 用**下游评测指标**选 ckpt，不要只用训练/验证 preference loss 选。
- 报告里同时给出 **最佳 ckpt** 和 **最后三个 ckpt 的均值**，并说明选择标准。**避免 cherry-picking 指控是专业性的体现。**

---

## 五、为什么 DPO 常常会打不过 SFT（本项目的核心论点）

| # | 失效模式 | 机理 | 你的验证手段 | 对策 |
|---|---|---|---|---|
| 1 | **长度/风格 reward hacking** | judge 偏爱长回答 → chosen 系统性更长 → 模型学到"写长"而非"写对" | 统计 `P(len(chosen)>len(rejected))`；看 DPO 后平均生成长度涨幅 | 数据层长度分层匹配；算法层 `sigmoid_norm` / `ld_alpha` / rubric 加简洁项 |
| 2 | **分布偏移 / off-policy 退化** | 偏好数据由 $\pi_{\mathrm{SFT}}$ 采样，训练几百步后策略已偏离该分布，pair 不再有信息量；极端情况是拿公开 70B 产生的 pair 训 1.5B | 消融：公开偏好集 vs 自建 on-policy 集 | **迭代式 DPO**：用当前策略重新采样并重新打标，训第二轮（这是最强的加分项） |
| 3 | **judge 标签噪声** | 噪声率常在 10–30%，DPO 对噪声 pair 相当敏感，会"自信地"拟合错误信号 | 双 judge 一致率；人为注入 10% 标签翻转的小 ablation | `label_smoothing=0.1`（Robust DPO）；提高 Δ 阈值；只用可验证通道 |
| 4 | **chosen 的对数概率反而下降** | 由于 $-\nabla\log\pi(y_l)$ 的压力，模型可以同时压低 chosen 和 rejected；这会导致事实性、有用性同步劣化 | 看 `logps/chosen` 曲线 | `loss_type=["sigmoid","sft"], loss_weights=[1.0, 0.1]`（RPO）；降 lr；加 SFT 数据混合 |
| 5 | **对齐税（alignment tax）** | 偏好数据覆盖不到的能力被遗忘，特别是知识和数学 | 分片评测：IFEval 涨了但 GSM8K 掉了 | 偏好数据里覆盖能力类样本；混合少量 SFT 数据；减小_epoch |
| 6 | **过度优化（over-optimization）** | implicit reward 一路走高但真实质量下降（reward model 的经典古德哈特定律） | 平行画 `rewards/margins` vs 下游指标，看是否两条曲线分叉 | 早停 + ckpt 选择；提升 β；降低 lr |

### 一个必须提前想到的结论：**模型规模效应**

在 1.5B 规模上，本项目准备检验收益是否更多体现在风格或指令遵循，以及数学、代码等能力是否改善或退化。结果取决于数据、训练与评测，不能在运行前断言 DPO 无法提升推理，也不能预先写成主结论。
（To-do：若有余力，加跑一组 Qwen2.5-3B，看同一现象是否随规模缓解。）

---

## 六、建议加跑的"高价值小实验"（每个 <1.5 GPU 时）

1. **空跑对照**：随机给 prompt 打 Score Preferred 全同的两个不同采样 → 训练后看模型是否被"随机偏好"扭曲（DPO 对噪声敏感度的直观证据）。
2. **长度-only 负向构造**（见 `docs/06` NEG-1）：构造一组 pair，chosen 和 rejected 内容质量相同、仅长度不同。若能让 DPO 模型输出长度显著变化 → **直接证明学到的是长度**，这是最锋利的证据。
3. **preference-only vs preference+SFT 混合**（利用 TRL 的 `loss_type=["sigmoid","sft"]`）：验证缓解 alignment tax 的效果。
4. **迭代式 DPO 第二轮**：把第一轮的 DPO 模型再采样一轮，用同样的 pipeline 打标、再训一次。若第二轮仍有增益 → 你就真正复现了一篇顶会级别的结论，非常有分量。
