# SmolLM3-3B 从零训练完整计划

> 基于仓库中实际训练配置文件的精确复现方案

---

## 第一阶段：环境准备（预计 1-2 天）

### 1.1 硬件资源申请

| 资源 | 规格 | 用途 |
|------|------|------|
| GPU | 384 × NVIDIA H100 (80GB) | 训练 |
| 节点 | 48 个节点，每节点 8 卡 | SLURM 集群 |
| 网络 | InfiniBand / RoCE 高速互联 | 分布式通信 |
| 本地存储 | 每节点 ≥2TB NVMe SSD (`/scratch`) | 数据缓存 & checkpoint |
| 共享存储 | ≥50TB 高性能文件系统 (`/fsx`) | 代码 & 模型存储 |
| 对象存储 | S3 兼容存储 | 数据集 & checkpoint 持久化 |

### 1.2 软件环境搭建

```bash
# 1. 克隆 Nanotron 训练框架 (SmolLM3 专用分支)
git clone https://github.com/huggingface/nanotron -b smollm3
cd nanotron
pip install -e ".[all]"

# 2. 安装 Datatrove 数据处理库
git clone https://github.com/huggingface/datatrove -b nouamane/avoid-s3
cd datatrove
pip install -e .

# 3. 安装 LightEval 评估框架
pip install lighteval[vllm]

# 4. 安装其他依赖
pip install flash-attn --no-build-isolation
pip install wandb s5cmd
```

**关键版本要求**：
- Python 3.10+
- PyTorch 2.x + CUDA 12.4
- Flash Attention 2
- NCCL 最新版（分布式训练通信）

---

## 第二阶段：数据准备（预计 3-5 天）

### 2.1 数据集下载清单

所有数据集来源于 HuggingFace: `HuggingFaceTB/smollm3-pretraining-datasets`

#### 通用网页文本（占比约 70%）

| 数据集 | 权重 | 来源 |
|--------|------|------|
| FineWeb-Edu | 33.3% | `HuggingFaceFW/fineweb-edu` |
| DCLM | 37.0% | `mlfoundations/dclm-baseline-1.0` |
| PES2O | 2.0% | `allenai/dolmino-mix-1124` (pes2o) |
| Wikipedia | 0.1% | `allenai/dolmino-mix-1124` (wiki) |
| StackExchange | 0.4% | `allenai/dolmino-mix-1124` (stackexchange) |

#### 多语言数据（占比约 10%）

| 语言 | 权重 | 来源 |
|------|------|------|
| 法语 | 1.6% | FineWeb2-HQ `fra_Latn` |
| 西班牙语 | 2.0% | FineWeb2-HQ `spa_Latn` |
| 德语 | 2.2% | FineWeb2-HQ `deu_Latn` |
| 意大利语 | 1.05% | FineWeb2-HQ `ita_Latn` |
| 葡萄牙语 | 1.0% | FineWeb2-HQ `por_Latn` |
| 中文 | 1.0% | FineWeb2-HQ `cmn_Hani` |
| 俄语 | 1.0% | FineWeb2-HQ `rus_Cyrl` |
| 波斯语 | 0.3% | FineWeb2-HQ `fas_Arab` |
| 日语 | 0.325% | FineWeb2-HQ `jpn_Jpan` |
| 韩语 | 0.325% | FineWeb2 `kor_Hang` |
| 印地语 | 0.325% | FineWeb2 `hin_Deva` |
| 泰语 | 0.325% | FineWeb2 `tha_Thai` |
| 越南语 | 0.325% | FineWeb2-HQ `vie_Latn` |
| 希腊语 | 0.225% | FineWeb2-HQ `ell_Grek` |

#### 数学数据（占比约 3%）

| 数据集 | 权重 | 来源 |
|--------|------|------|
| InfiWebMath 3+ | 1.0% | `HuggingFaceTB/finemath` (infiwebmath-3plus) |
| FineMath 3+ | 1.7% | `HuggingFaceTB/finemath` (finemath-3plus) |

#### 代码数据（占比约 17%）

| 语言 | 权重 | 来源 |
|------|------|------|
| Python | 2.5% | The Stack v2 |
| Java | 1.3% | The Stack v2 |
| JavaScript | 1.3% | The Stack v2 |
| C++ | 1.8% | The Stack v2 |
| C | 0.7% | The Stack v2 |
| C# | 0.6% | The Stack v2 |
| PHP | 0.6% | The Stack v2 |
| TypeScript | 0.3% | The Stack v2 |
| 其他 (Swift/SQL/Ruby/Md/HTML/Rust/Go/Shell) | ~2.5% | The Stack v2 |
| Pull Requests | 0.6% | The Stack v2 |
| Kaggle / Jupyter / GitHub Issues | ~1.2% | The Stack v2 |

### 2.2 数据 Tokenization

使用 Llama 3.2 tokenizer (`meta-llama/Llama-3.2-1B`)，vocab_size = 128,256

```bash
# 使用 Datatrove 进行 tokenization
# token_size_in_bytes: 4
# 输出格式：预分词的 global-chunks 或 individual-chunks
python -m datatrove.pipeline \
  --tokenizer meta-llama/Llama-3.2-1B \
  --sequence_length 4096 \
  --output_path /scratch/smollm3-data-part1/
```

**存储估算**：
- 11T tokens × 4 bytes/token = ~44 TB 原始 tokenized 数据
- 加上索引文件和冗余，预估需要 **50-60 TB** 存储空间

---

## 第三阶段：预训练 Stage 1（0 → 8T tokens，约 18 天）

### 3.1 模型架构配置

```yaml
model_config:
  # 基于 Qwen2 架构 + 自定义修改
  hidden_size: 2048
  num_hidden_layers: 36
  num_attention_heads: 16
  num_key_value_heads: 4          # GQA，4 个 KV 组
  intermediate_size: 11008
  hidden_act: silu
  max_position_embeddings: 4096
  vocab_size: 128256
  rope_theta: 50000.0
  no_rope_layer: 4                # NoPE：每 4 层移除 RoPE
  tie_word_embeddings: true
  rms_norm_eps: 1.0e-06

  # 性能优化
  _attn_implementation: flash_attention_2
  _fused_rms_norm: true
  _fused_rotary_emb: true
  _use_doc_masking: true          # 文档间 attention mask
  _use_qkv_packed: true
```

### 3.2 训练超参数

```yaml
tokens:
  micro_batch_size: 3
  sequence_length: 4096
  batch_accumulation_per_replica: 1
  train_steps: 4720000
  # global_batch_size = micro_batch_size × DP = 3 × 192 = 576 sequences
  # = 576 × 4096 = 2,359,296 tokens/step ≈ 2.36M tokens/step

optimizer:
  name: adamW
  learning_rate: 0.0002           # 2e-4
  adam_beta1: 0.9
  adam_beta2: 0.95
  adam_eps: 1.0e-08
  weight_decay: 0.1
  clip_grad: 1.0
  accumulate_grad_in_fp32: true
  # Embedding 层不做 weight decay
  weight_decay_exclude_named_params: [".*token_embedding.*"]

learning_rate_scheduler:
  lr_warmup_steps: 2000           # 线性 warmup
  lr_decay_starting_step: 4198001 # 第 419.8 万步开始衰减
  lr_decay_steps: 522000          # 衰减持续 52.2 万步
  lr_decay_style: linear
  min_decay_lr: 0
```

### 3.3 分布式训练配置

```yaml
parallelism:
  dp: 192                         # 数据并行
  tp: 2                           # 张量并行
  pp: 1                           # 流水线并行（不使用）
  context_parallel_size: 1
  tp_mode: REDUCE_SCATTER
  tp_linear_async_communication: true
  tp_recompute_allgather: true
```

### 3.4 启动训练

```bash
# 设置环境变量
export CUDA_DEVICE_MAX_CONNECTIONS=1

# SLURM 提交（48 节点 × 8 GPU）
sbatch --nodes=48 --gres=gpu:8 launch.slurm

# 或单节点测试（修改 DP=4）
CUDA_DEVICE_MAX_CONNECTIONS=1 torchrun \
  --nproc_per_node=8 \
  run_train.py \
  --config-file smollm3/stage1_8T.yaml
```

### 3.5 Checkpoint 策略

- 每 **2000 步**保存一次 checkpoint
- Checkpoint 自动上传到 S3
- 支持断点续训（`resume_checkpoint_path`）
- Stage 1 结束于约 step 3,450,000（8T tokens）

### 3.6 评估监控

- 每 **4000 步**自动触发 LightEval 评估
- 使用 2×H100 (DP=4, TP=2) 独立评估
- 评估 benchmark: MMLU, GSM8K, ARC, HellaSwag 等
- Weights & Biases 实时日志监控

---

## 第四阶段：预训练 Stage 2（8T → 9T tokens，约 3 天）

### 4.1 数据配方调整

Stage 2 相比 Stage 1 的关键变化：
- **新增数据集**:
  - InfiWebMath 4+ (1.0%)
  - FineMath 4+ (2.0%)
  - MegaMath-Web-Pro (2.0%)
  - MegaMath-QA-Qwen (0.08%)
  - MegaMath-Text-Code-Block (2.0%)
- **代码数据升级**: 部分编程语言切换到 Stack-Edu-Real（更高质量）
- **下采样**: 越南语从 0.325% 降至 0.005%（已训练过多 epoch）

### 4.2 续训配置

```yaml
# 从 Stage 1 的 step 3,450,001 开始
start_training_step: 3450001
resume_checkpoint_path: s3://smollm3/.../3450000

# 学习率保持不变，继续 WSD 调度器的 stable 阶段
```

---

## 第五阶段：预训练 Stage 3 — 衰减阶段（9T → 11T tokens，约 3 天）

### 5.1 数据配方大幅调整

**核心变化**：大幅增加推理和数学数据的占比

| 类别 | Stage 1 占比 | Stage 3 占比 | 变化 |
|------|-------------|-------------|------|
| FineWeb-Edu | 33.3% | 20.0% | ↓ |
| DCLM | 37.0% | 30.0% | ↓ |
| MegaMath 系列 | 0% | 6.6% | ↑↑ 新增 |
| Python 代码 | 2.5% | 7.0% | ↑↑ |
| C++ 代码 | 1.8% | 4.4% | ↑↑ |
| 推理数据集 | 0% | ~1.8% | ↑↑ 新增 |

**新增推理数据集**：
- OpenMathInstruct-2 (0.5%)
- OpenMathReasoning (0.5%)
- OpenCodeReasoning (0.05%)
- Natural Reasoning (0.1%)
- Tiny-GSM Problem Solving (0.3%)
- Tiny-GSM 2 Students (0.3%)
- Dolmino Math Synth (0.06%)

**新增知识数据**：
- 多语言 Wikipedia (0.8%)
- Cosmopedia2 (0.4%)

### 5.2 学习率衰减

```yaml
# 从 step 4,198,001 开始线性衰减
lr_decay_starting_step: 4198001
lr_decay_steps: 522000
min_decay_lr: 0
# 到 step 4,720,000 结束，LR 降至 0
```

---

## 第六阶段：长上下文扩展训练（可选，约 4 天）

### 6.1 阶段一：4K → 32K 上下文

```yaml
# 关键配置变更
sequence_length: 32768
max_position_embeddings: 32768
rope_theta: 2000000.0            # 从 50000 增大到 200万
_attn_implementation: llama3_ring_attention  # 使用 Ring Attention

# 并行策略调整
dp: 12
tp: 2
context_parallel_size: 4         # 上下文并行
# 总 GPU: 12 × 2 × 4 = 96 卡

# 训练参数
micro_batch_size: 1
batch_accumulation_per_replica: 6
train_steps: 20000
learning_rate: 0.00002           # 2e-5（比预训练低 10 倍）
lr_warmup_steps: 1000
lr_decay_style: cosine
```

**新增长上下文数据**：
- 推理数据（无 ChatML 格式，17M tokens，4k-32k 长度）：9%
- 推理数据（Tulu ChatML 格式，580k 样本）：1%

### 6.2 阶段二：32K → 64K 上下文

- 序列长度进一步扩展至 65536
- 使用 YaRN 位置编码插值
- 训练步数更少

---

## 第七阶段：SFT（监督微调）& 对齐（预计 2-3 天）

> 参考仓库 `text/finetuning/` 目录

### 7.1 指令微调（SFT）
- 在 base 模型上进行指令跟随训练
- 添加 chat template 和 tool use 能力
- 启用 extended thinking（思维链模式）

### 7.2 偏好对齐（DPO/RLHF）
- 使用偏好数据进行 DPO 训练
- 优化模型输出质量

---

## 总时间线与资源汇总

```
┌──────────────────────────────────────────────────────────────────┐
│                    SmolLM3-3B 训练总时间线                        │
├──────────┬───────────┬───────────┬──────────────────────────────┤
│   阶段   │   时间     │    GPU    │           说明               │
├──────────┼───────────┼───────────┼──────────────────────────────┤
│ 环境准备  │  1-2 天   │    -      │ 软件安装、集群配置             │
│ 数据准备  │  3-5 天   │    -      │ 下载 & tokenize ~50TB 数据    │
│ Stage 1  │  ~18 天   │ 384×H100  │ 0→8T tokens，主体预训练       │
│ Stage 2  │  ~3 天    │ 384×H100  │ 8T→9T tokens，增强数学能力     │
│ Stage 3  │  ~3 天    │ 384×H100  │ 9T→11T tokens，衰减+推理增强  │
│ 长上下文  │  ~4 天    │ 96×H100   │ 4K→32K→64K 上下文扩展        │
│ SFT/对齐  │  2-3 天   │ 16-64×H100│ 指令微调 + 偏好对齐           │
├──────────┼───────────┼───────────┼──────────────────────────────┤
│ 总计     │ ~34-38 天  │           │                              │
└──────────┴───────────┴───────────┴──────────────────────────────┘
```

### 算力成本估算

| 阶段 | GPU-hours | 云计算成本 (H100 @$2.5/hr) |
|------|-----------|---------------------------|
| Stage 1-3 预训练 | 384 × 24 × 24 = **221,184** | **$553,000** |
| 长上下文训练 | 96 × 4 × 24 = **9,216** | **$23,000** |
| SFT/对齐 | 64 × 3 × 24 = **4,608** | **$11,500** |
| **总计** | **~235,000 GPU-hours** | **~$587,500** |

---

## 关键注意事项

### 训练稳定性
1. **Embedding 不做 weight decay** — 按照 OLMo 2 的做法，排除 `.*token_embedding.*`
2. **FP32 梯度累积** — `accumulate_grad_in_fp32: true` 保证数值精度
3. **梯度裁剪** — `clip_grad: 1.0` 防止梯度爆炸
4. **CUDA_DEVICE_MAX_CONNECTIONS=1** — 限制 CUDA 连接数，提升 NCCL 性能

### 数据质量
1. **文档间 Masking** — `_use_doc_masking: true`，避免跨文档 attention 污染
2. **数据配方渐进调整** — 三个阶段逐步增加高质量数学/代码/推理数据
3. **监控 epoch 数** — 如果某子集被过多重复使用（如越南语），及时下采样

### 容错机制
1. **每 2000 步保存 checkpoint** — 最多损失约 1 小时训练
2. **S3 自动上传** — 防止本地存储故障导致 checkpoint 丢失
3. **断点续训** — 通过 `resume_checkpoint_path` 恢复全部状态（模型、优化器、LR 调度器）

### 评估策略
1. **定期评估** — Stage 1 每 4000 步，Stage 3 每 6000 步
2. **独立评估集群** — 使用 2×H100 运行 LightEval，不影响训练
3. **W&B 监控** — 实时跟踪 loss、梯度范数、学习率等指标
