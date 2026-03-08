# SmolLM Training Resource Estimates

This document summarizes the computational resources required to train SmolLM models from scratch, based on the configurations in this repository.

## SmolLM3-3B (Primary Model)

### Model Architecture

| Parameter | Value |
|-----------|-------|
| Parameters | 3 billion |
| Hidden size | 2048 |
| Layers | 36 |
| Attention heads | 16 (KV heads: 4, GQA) |
| FFN intermediate size | 11,008 |
| Sequence length | 4096 (base) |
| Vocabulary size | 128,256 |
| Precision | bfloat16 |

### Hardware Requirements

| Resource | Specification |
|----------|---------------|
| GPUs | **384 × H100 (80GB)** |
| Nodes | 48 nodes × 8 GPUs/node |
| Parallelism | DP=192, TP=2, PP=1 |
| Total VRAM | ~30.7 TB |

### Training Configuration

| Parameter | Value |
|-----------|-------|
| Total training data | **11 trillion tokens** |
| Global batch size | 2.36M tokens/step |
| Micro batch size | 3 |
| Total training steps | ~4,720,000 |
| Learning rate | 2e-4 (WSD schedule) |
| Optimizer | AdamW (β1=0.9, β2=0.95) |
| Weight decay | 0.1 |
| Gradient clipping | 1.0 |

### Training Stages

1. **Stage 1 (0 → 8T tokens)**: General pretraining with FineWeb-Edu (33%), DCLM (37%), code, and multilingual data
2. **Stage 2 (8T → 9T tokens)**: Adds MegaMath datasets for enhanced mathematical reasoning
3. **Stage 3 (9T → 11T tokens)**: Decay stage with increased reasoning/math/code data (up to 44% of mixture)

### Time and Cost Estimates

| Metric | Estimate |
|--------|----------|
| Training duration | **~24 days** on 384 H100 GPUs |
| GPU-hours | ~221,184 |
| Cloud cost (H100 @ $2-3/hr) | **~$440K - $660K USD** |

## SmolLM2 Series (Smaller Models)

| Model | Parameters | Estimated GPU Requirement |
|-------|------------|--------------------------|
| SmolLM2-135M | 135M | Single-digit A100/H100 GPUs |
| SmolLM2-360M | 360M | Tens of A100/H100 GPUs |
| SmolLM2-1.7B | 1.7B | ~100+ H100 GPUs |

## Data Sources

- **Web text**: FineWeb-Edu, DCLM
- **Code**: The Stack v2 (15+ programming languages)
- **Math**: FineMath, InfiMM-WebMath, MegaMath
- **Multilingual**: FineWeb2-HQ (French, Spanish, German, Chinese, Japanese, Arabic, etc.)
- **Knowledge**: Wikipedia, StackExchange, Cosmopedia2, PES2O

## Software Stack

- **Training framework**: [Nanotron](https://github.com/huggingface/nanotron/tree/smollm3)
- **Data processing**: [Datatrove](https://github.com/huggingface/datatrove)
- **Evaluation**: LightEval + vLLM
- **Monitoring**: Weights & Biases

## Configuration Files

Training configs are located in `text/pretraining/smollm3/`:

- `stage1_8T.yaml` — Stage 1 (0-8T tokens)
- `stage2_8T_9T.yaml` — Stage 2 (8T-9T tokens)
- `stage3_9T_11T.yaml` — Stage 3 (9T-11T tokens)
- `long_context_4k_to_32k.yaml` — Long context extension
- `long_context_32k_to_64k.yaml` — Extended context training
