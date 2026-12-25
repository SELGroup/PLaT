<div align="center">

# PLaT: Latent Chain-of-Thought as Planning

<h3>Decoupling Reasoning from Verbalization</h3>

<p>
  <a href="https://openreview.net/forum?id=AaaogEZLc6"><img src="https://img.shields.io/badge/ICLR%202027-Accepted-brightgreen.svg" alt="ICLR 2027"></a>
  <a href="https://arxiv.org/abs/2601.21358"><img src="https://img.shields.io/badge/arXiv-2601.21358-b31b1b.svg" alt="arXiv"></a>
  <a href="https://github.com/yunsaijc/PLaT"><img src="https://img.shields.io/badge/GitHub-PLaT-181717.svg?logo=github" alt="GitHub"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.10+-blue.svg" alt="Python"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.7+-ee4c2c.svg" alt="PyTorch"></a>
</p>

<p>
  <strong>Jiecong Wang</strong><sup>1</sup>,
  <strong>Hao Peng</strong><sup>1</sup>,
  <strong>Zhanyi Wang</strong><sup>2</sup>,
  <strong>Chunyang Liu</strong><sup>3</sup>,
  <strong>Guanlin Wu</strong><sup>4</sup>
</p>

<p>
  <sup>1</sup>Beihang University &nbsp;&middot;&nbsp;
  <sup>2</sup>QI-ANXIN GROUP &nbsp;&middot;&nbsp;
  <sup>3</sup>Didi International Business Group &nbsp;&middot;&nbsp;
  <sup>4</sup>National University of Defense Technology
</p>

</div>

---

## News

- **[ICLR 2027]** **PLaT** has been accepted to **[ICLR 2027](https://openreview.net/forum?id=AaaogEZLc6)**!
- **[Code]** Released the updated codebase with fixed-token segmentation, lazy readout, and multi-sample Pass@k evaluation.
- **[Paper]** Updated manuscript available on [arXiv](https://arxiv.org/abs/2601.21358) and [OpenReview](https://openreview.net/forum?id=AaaogEZLc6).

---

## Overview

Chain-of-Thought (CoT) reasoning is constrained by the computational cost and early discrete token commitments of explicit text generation, while existing latent reasoning methods often lack an intermediate textual readout interface and rely on a pre-specified number of latent steps.

**PLaT (Planning with Latent Thoughts)** decouples latent planning from verbalization through two separate modules jointly trained via text reconstruction:

- **Planner**: Autoregressively evolves continuous latent planning states conditioned on the question and preceding latent states, without feeding decoded text back into the recurrence.
- **Decoder**: An independent language model that reads out a text segment (up to $K$ tokens) from each latent group on demand, enabling intermediate inspection and diverse candidate generation from a single deterministic latent trajectory.
- **Answer-Aware Adaptive Stopping**: Latent rollout terminates dynamically once the Decoder produces the answer prefix (`The answer is:`) followed by EOS, allowing problem-dependent latent chain lengths rather than a fixed budget.

<p align="center">
  <img src="assets/comparison.png" width="88%" alt="Comparison of PLaT and other reasoning strategies">
</p>

<p align="center">
  <img src="assets/framework.png" width="95%" alt="PLaT framework">
</p>

---

## Key Results

### GSM8K-Trained Models (Pass@k, %)

Main evaluation across four mathematical reasoning benchmarks using $K=8$ (`PLaT-8`, $L=1$), averaged over three sampling runs ($T=0.9$):

| Backbone | Method | GSM8K @1 | GSM8K @32 | GSM8K @64 | GSM8K @128 | GSM-Hard @128 | SVAMP @128 | MultiArith @128 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GPT-2** | CoT-SFT *(explicit)* | 35.30 | 74.20 | 80.41 | 86.33 | 22.52 | 75.47 | 99.63 |
| | Coconut | 32.94 | 55.69 | 61.45 | 66.19 | 16.15 | 56.45 | 93.33 |
| | CODI | **40.16** | **63.00** | 67.12 | 69.90 | 16.53 | 58.13 | **96.67** |
| | **PLaT-8** | 18.35 | 59.51 | **67.74** | **76.08** | **18.88** | **66.45** | 91.94 |
| **Llama-3.2-1B** | CoT-SFT *(explicit)* | 49.96 | 86.62 | 90.45 | 93.18 | 27.72 | 93.37 | 100.00 |
| | Coconut | 27.52 | 49.28 | 53.68 | 58.07 | 14.18 | 56.97 | 89.44 |
| | CODI | **54.55** | **69.11** | 71.08 | 72.37 | 17.55 | 73.00 | 98.33 |
| | **PLaT-8** | 36.20 | 68.73 | **75.28** | **80.59** | **19.75** | **74.47** | **98.70** |
| **Llama-3.2-3B** | CoT-SFT *(explicit)* | 58.88 | 92.90 | 95.27 | 96.71 | 44.12 | 97.83 | 100.00 |
| | Coconut | 28.38 | 62.32 | 70.18 | 75.87 | 19.13 | 65.43 | 97.96 |
| | CODI | **57.16** | **76.72** | **80.44** | 83.24 | **20.89** | **84.60** | **100.00** |
| | **PLaT-8** | 39.85 | 73.82 | 80.09 | **84.79** | 20.87 | 82.87 | 99.63 |

### Scaling Beyond $k=128$ (Llama-3.2-1B, GSM8K, %)

| Method | $k=32$ | $k=64$ | $k=128$ | $k=256$ | $k=512$ | $k=1024$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| CoT-SFT *(explicit)* | 86.28 | 90.07 | 93.03 | 95.00 | 96.66 | 98.18 |
| Coconut | 47.46 | 52.99 | 57.16 | 62.47 | 66.34 | 70.89 |
| CODI | 69.90 | 71.87 | 72.71 | 72.93 | 73.39 | 73.84 |
| **PLaT-8** | **70.66** | **76.12** | **80.36** | **84.84** | **88.55** | **90.90** |

### Longer-Form Reasoning on OpenR1-Math (Llama-3.2-1B, %)

| Method | MATH-500 @1 | MATH-500 @128 | AIME 2024 @128 | AIME 2025 @128 | MATH-500 Common Selector |
| :--- | :---: | :---: | :---: | :---: | :---: |
| CoT-SFT *(explicit)* | 16.07 | 77.87 | 17.78 | 21.11 | 73.2% (366/500) |
| Coconut | 5.53 | 27.20 | 3.33 | 10.00 | 27.6% (138/500) |
| CODI | **7.27** | 38.60 | **18.89** | 3.33 | 37.4% (187/500) |
| **PLaT-16** | 2.33 | **45.07** | 16.67 | **16.67** | **44.2% (221/500)** |

---

## Project Structure

```text
PLaT/
├── assets/
│   ├── comparison.png           # Paradigm comparison figure
│   └── framework.png            # PLaT architecture diagram
├── configs/
│   ├── gpt2_gsm8k_k8.json       # GPT-2 GSM8K (PLaT-8)
│   ├── llama1b_gsm8k_k8.json    # Llama-3.2-1B GSM8K (PLaT-8)
│   ├── llama3b_gsm8k_k8.json    # Llama-3.2-3B GSM8K (PLaT-8)
│   ├── llama1b_openr1_k16.json  # Llama-3.2-1B OpenR1-Math (PLaT-16)
│   └── llama1b_openr1_k32.json  # Llama-3.2-1B OpenR1-Math (PLaT-32)
├── scripts/
│   ├── train.sh                 # Distributed training launcher
│   └── eval.sh                  # Sampling / greedy evaluation launcher
├── src/
│   ├── model.py                 # Planner, projection, independent Decoder, and rollout
│   ├── segment_policies.py      # Fixed-token and semantic-step segmentation
│   ├── openr1_data.py           # OpenR1-Math data adapter
│   ├── answer_judge.py          # Numeric and symbolic answer evaluation
│   └── gpqa.py                  # Multiple-choice evaluation helper
├── train.py                     # End-to-end training entry point
├── eval.py                      # Pass@k and lazy-readout evaluation entry point
└── requirements.txt
```

---

## Getting Started

### Installation

```bash
git clone https://github.com/yunsaijc/PLaT.git
cd PLaT
pip install -r requirements.txt
```

### Data Preparation

Place the GSM8K-Aug JSON files under `data/`:

```text
data/
├── gsm_train.json
├── gsm_valid.json
└── gsm_test.json
```

Each JSON record should contain `question`, `steps` (list of reasoning steps), and `answer`. For OpenR1-Math training, place the JSONL file at `data/openr1_math_train.jsonl` (or update `openr1_data_path` in the config).

### Training

Update `model_name_or_path` in `configs/*.json` if loading from a local model directory, then launch training:

```bash
# Train PLaT-8 with Llama-3.2-1B-Instruct on GSM8K-Aug
NUM_GPUS=1 CONFIG_PATH=configs/llama1b_gsm8k_k8.json bash scripts/train.sh

# Train PLaT-8 with GPT-2 on GSM8K-Aug
NUM_GPUS=1 CONFIG_PATH=configs/gpt2_gsm8k_k8.json bash scripts/train.sh

# Train PLaT-16 with Llama-3.2-1B-Instruct on OpenR1-Math
NUM_GPUS=1 CONFIG_PATH=configs/llama1b_openr1_k16.json bash scripts/train.sh
```

Each saved checkpoint includes `plat_config.json`, which `eval.py` automatically restores so training and inference share identical segmentation and latent-state settings.

### Evaluation

```bash
# Multi-sample Pass@k evaluation (k=1, 32, 64, 128)
CKPT_DIR=outputs/gsm8k_llama1b_plat_k8/Llama-3.2-1B-Instruct/ep_6/lr_0.0008/seed_11 \
DATA_PATH=data/gsm_test.json \
MODE=sample K=128 REPORT_KS=1,32,64,128 \
bash scripts/eval.sh

# Greedy inference with lazy readout
CKPT_DIR=outputs/gsm8k_llama1b_plat_k8/Llama-3.2-1B-Instruct/ep_6/lr_0.0008/seed_11 \
DATA_PATH=data/gsm_test.json \
MODE=greedy LAZY_DECODE=True \
bash scripts/eval.sh
```

---

## Citation

If you find this work helpful, please consider citing our paper:

```bibtex
@misc{wang2026latentchainofthoughtplanningdecoupling,
      title={Latent Chain-of-Thought as Planning: Decoupling Reasoning from Verbalization},
      author={Jiecong Wang and Hao Peng and Zhanyi Wang and Chunyang Liu and Guanlin Wu},
      year={2026},
      eprint={2601.21358},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2601.21358},
}
```
