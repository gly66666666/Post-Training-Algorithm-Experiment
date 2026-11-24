# 2026-10-16 CUDA 12.4 依赖适配验收

目的：在平台仅提供 PyTorch 2.5.1 / CUDA 12.4.1 / Python 3.11 镜像、宿主机为驱动 550 的条件下，保留镜像与驱动，在用户虚拟环境采用 PyTorch 2.6.0 CUDA 12.4 构建。操作见 [适配手册](../legacy-docs/11-CUDA12.4镜像适配.md)。

**本次实际运行环境是 Windows、Python 3.12.14、PyTorch 2.6.0+cpu。** 这证明依赖、数据处理、生产 Trainer 控制与恢复的 CPU 路径可用；没有租用/连接服务器，没有安装或验证 Linux CUDA 12.4 内核，没有下载和训练 1.5B 权重。

固定依赖见 [CUDA 12.4 训练声明](../requirements.train.cu124.txt)，完整本地依赖见 [Windows CPU 锁](2026-10-16-cu124-windows-cpu.lock.txt)。CPU 锁不能直接用于云端；云端须明确安装 `cu124` 构建、执行 `pip check` 并另存 `pip freeze`。

| 检查 | 实际结果 |
|---|---|
| 依赖 | pip check 无冲突；固定版本、Trainer 与 Qwen 导入通过 |
| pilot 接口 | mini_zh_sft / mini_zh_dpo 两份配置通过真实 Config/Trainer 检查 |
| 六份真实中文数据 | 全量模板与长度检查通过；SFT 训练最大 632 token，偏好训练最大 583 token |
| SFT 真实预处理 | 128 条实际 input_ids / assistant_masks 与统一模板逐条相同；实际 collator 监督检查通过 |
| DPO 真实预处理 | 64 对训练、16 对验证逐条相同；最长 prompt 分别为 570 / 559 token；无截断或额外 EOS |
| SFT 断点恢复 | 直接运行生产训练入口；微型随机 Qwen + LoRA 连续 4 步与中断 2 步后恢复到 4 步，最大参数差异 0.0 |
| DPO 断点恢复 | 相同条件，最大参数差异 0.0；run_config 确认 max_prompt_length=null |
| 生成评测入口 | 微型模型、两条合成 fixture 的 generate / score / compare 通过；不报告为能力分数 |
| 失败守卫 | CPU 环境执行 --require-cuda 返回失败；旧版不支持的 sigmoid_norm 明确失败 |
| 默认环境回归 | torch 2.9 / TRL 1.15 的 8 份接口配置通过；原 CPU 参考后端 SFT/DPO 恢复差异仍均为 0.0 |
| 标准库测试 | 19 项通过；仓库结构、真实数据 hash/隔离检查通过 |

机器可读证据见 [验收 JSON](2026-10-16-cu124-compatibility.json)。原始运行产物位于本地忽略目录 `outputs/cpu-integration-f0174351/`、`outputs/cpu-integration-55c52065/`、`outputs/verification/`；JSON 归档了相应结果，模型与检查点不随代码发布。

## 为什么需要兼容代码

TRL 0.22.2 的 DPO 默认将 prompt 限制为 512 token，真实中文小集有超过该长度的上下文；其 tokenizer 还会无条件在 completion 后追加 EOS。`scripts/dpo_compat.py` 在旧接口中直接保留统一模板产生的 token，`training_setup.py` 将未明确指定的 max_prompt_length 设为 null，并保持整体 max_length 的硬限制。训练后端初始化后逐条核对实际 tokens，输出 `actual_dpo_tokens.json`。

TRL 0.22.2 不实现 sigmoid_norm。该消融需要默认环境；当前 profile 的 pilot 使用 sigmoid，不用修改算法来伪装兼容。断点 manifest 新增 tokenization_contract 标识，之前缺少该标识的检查点会被拒绝，切换环境或协议时应新开实验目录。

## 复核命令

安装本 profile 后执行：

```bash
python -m pip check
python scripts/00_check_cu124.py
python scripts/00_lint_config.py --config configs/mini_zh_sft.yaml --config configs/mini_zh_dpo.yaml
python tests/check_trainer_preparation.py --revision 8faed761d45a263340a0528343f099c05c9a4323
python tests/run_cpu_integration.py --direct
```

本轮真实 tokenizer 检查使用上轮已按该 revision 缓存的本地目录，命令中的 `--tokenizer` 指向该目录，不发起网络下载。CPU 恢复测试使用单层 hidden_size=32 的随机 Qwen、字节 tokenizer 和合成测试样本，不使用真实 1.5B 权重；两种环境的参数只在各自环境内比较，不声称跨版本训练结果相同。

云端另需执行 `python scripts/00_check_cu124.py --require-cuda`，再做实际 1.5B 的 SFT → DPO、小步恢复与独立生成评测，记录显存、耗时和费用。
