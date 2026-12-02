# A³Bench: Compositional Reasoning over Aggressive Interactions in Videos

[![Paper](https://img.shields.io/badge/arXiv-2611.24762-b31b1b.svg)](https://arxiv.org/abs/2611.24762v1)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-A3Bench-yellow)](https://huggingface.co/datasets/A3Bench/aggressive-behavior-videos)
[![Project Page](https://img.shields.io/badge/Project-Page-blue)](https://a3bench.github.io/a3bench/)

Official code and dataset for **A³Bench: Compositional Reasoning over Aggressive Interactions in Videos**.

**Authors:** Austin C Baker\*, Raiyaan Abdullah\*, Daniel Zeev Yoffe, Shruti Vyas, and Yogesh S Rawat<br>
\* Joint first authors

🎉 September 24, 2026: Our work was accepted to the NeurIPS 2026 Evaluations and Datasets Track.

## Overview

Multimodal large language models can often recognize coarse aggression, but they struggle to determine who initiated an action, who received it, and how visible participants are related. We introduce **A³Bench**, a benchmark containing **2,683 video clips** and **15,004 diagnostic VQA pairs** for evaluating aggressive action and participant-role association. Questions span Basic, Compound, and Detailed reasoning, and our evaluation covers 17 model configurations. We also introduce role-graph prompting, a structured formulation that links persons, interactions, directions, roles, and aggressive actions.

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Pre-generate questions (one-time, no GPU needed)
python generate_questions_local.py annotations.json -o generated_questions.json

# 3. Run evaluation
./eval_model.sh --file generated_questions.json --model qwen-7b
```

## Project Structure

```
prompt_generator/
  generator.py              # Question generation logic
  answer_bank.py            # Distractor answer pool builder
  templates.py              # 20 question type templates
  generate_questions.py     # Module for pre-generating questions
  evaluation/
    run_evaluation.py        # Single-process evaluation CLI
    parallel_runner.py       # Multi-GPU subprocess orchestrator
    gpu_worker.py            # Per-GPU worker process
    evaluator.py             # Core evaluation logic
    video_processor.py       # Frame extraction (OpenCV/Decord)
    model_loader/
      registry.py            # Model shortcut registry
      base.py                # BaseVLMLoader interface
      ovis.py, qwen_vl.py, internvl.py, ...  # Per-family loaders

eval_model.sh               # Main entry point for running evaluations
all_model_multi_gpu.sbatch   # SLURM batch script (called by eval_model.sh)
monitor_job.sh               # Real-time job monitoring
generate_questions_local.py  # Standalone question generation script
annotations.json             # Video annotations (aggressor, victim, action, etc.)
generated_questions.json     # Pre-generated questions (output of step 2)
videos/                      # Video files directory
```

## Evaluation Workflow

### Step 1: Generate Questions

Pre-generate questions once, then reuse across all models. This ensures every model answers the exact same questions for fair comparison.

```bash
python generate_questions_local.py annotations.json -o generated_questions.json
```

Options:
- `-d NUM` - Number of distractor answers per question (default: 7, giving 8 total options)
- `-o PATH` - Output file path

The current generator selects up to 9 questions per eligible video across its configured categories; the exact total depends on annotation validity. The released paper benchmark contains 15,004 diagnostic VQA pairs.

### Step 2: Run Model Evaluation

**Using eval_model.sh (recommended):**

```bash
# Evaluate a single model with pre-generated questions
./eval_model.sh --file generated_questions.json --model qwen-7b

# Without pre-generated questions (generates on-the-fly)
./eval_model.sh --model ovis-9b
```

The script submits a SLURM job and automatically starts monitoring it.

**Direct sbatch submission:**

```bash
# With questions file
sbatch --export=MODEL=qwen-7b,QUESTIONS_FILE=generated_questions.json all_model_multi_gpu.sbatch

# Without questions file
sbatch --export=MODEL=internvl2.5-8b all_model_multi_gpu.sbatch
```

**Direct Python (no SLURM):**

```bash
python -m prompt_generator.evaluation.parallel_runner \
    annotations.json videos/ \
    -m qwen-7b \
    -g 4 \
    --questions-file generated_questions.json
```

### Step 3: Monitor Jobs

Jobs are monitored automatically when using `eval_model.sh`. To monitor manually:

```bash
./monitor_job.sh <SLURM_JOB_ID>
```

Checks job status every 60 seconds, tails output/error logs, and reports the final state.

### Step 4: Review Results

Results are saved to `results_<model_name>/`:
- `evaluation_<timestamp>.json` - Full results with per-question accuracy
- `checkpoints/` - Per-GPU checkpoint files (for resume support)
- `logs/` - Per-GPU stdout/stderr logs

## Models Evaluated in the Paper

The paper evaluates 17 configurations. CLI shortcuts are shown only when they are currently defined in `prompt_generator/evaluation/model_loader/registry.py`; other configurations require their full model path, prompting mode, or external API implementation.

| Model configuration | Repository shortcut |
|---|---|
| ViCLIP | - |
| X-CLIP | - |
| gemma-4-26B-A4B-it | - |
| InternVideo2.5-8B | `internvideo-8b` |
| InternVL2.5-8B | `internvl2.5-8b` |
| InternVL3-9B | - |
| InternVL3.5-8B | - |
| LLaVA-Video-7B-Qwen2 | `llava-video-7b` |
| Ovis2.5-9B | `ovis-9b` |
| Qwen2.5-VL-7B-Instruct | `qwen-7b` |
| Qwen3-VL-8B-Instruct | - |
| VideoLLaMA3-7B | `videollama-7b` |
| Qwen2.5-VL-72B-Instruct | - |
| GPT-5.1 | - |
| Qwen3-VL-8B-Thinking | - |
| InternVL3.5-8B CoT prompt | - |
| InternVL3.5-8B DoT prompt | - |

## Question Types

The paper benchmark organizes nine diagnostic question subcategories into three reasoning tiers:

| Tier | Question subcategory | What it tests |
|---|---|---|
| Basic | Primary Action | Identify the aggressive action. |
| Basic | Role Identification | Assign a visible person the aggressor, victim, or bystander role. |
| Basic | Aggressor Identification | Identify who performs the aggressive action. |
| Basic | Victim Recognition | Identify who receives the aggressive action. |
| Compound | Action + Aggressors | Bind the action to the correct aggressor. |
| Compound | Action + Victims | Bind the action to the correct victim. |
| Compound | Aggressor + Victim | Identify both sides of the interaction. |
| Detailed | Aggressor + Action + Victim | Recover the complete who-did-what-to-whom structure. |
| Detailed | Sequence Verification | Select the complete structured event description. |

The generator also contains secondary templates used for additional analyses.

## Configuration

The SLURM script (`all_model_multi_gpu.sbatch`) has these defaults that can be edited directly:

| Parameter | Default | Description |
|---|---|---|
| `NUM_GPUS` | 4 | Number of GPUs for parallel evaluation |
| `NUM_FRAMES` | 8 | Video frames extracted per clip |
| `STAGGER_DELAY` | 30 | Seconds between GPU worker starts |
| `--thinking-budget` | 512 | Token budget for model reasoning |
| `--max-new-tokens` | 1024 | Max generation length |

## Checkpoint & Resume

Jobs automatically checkpoint after each video. If a job is interrupted (timeout, preemption), resubmitting the same command resumes from where it left off. Checkpoints are stored per-GPU in `results_<model>/checkpoints/`.

To start fresh and ignore existing checkpoints, add `--no-resume` to the Python command or clear the checkpoint directory.

## Annotations Format

Each entry in `annotations.json`:

```json
{
  "file_name": "punch_chatgpt_025.mp4",
  "action": "punch",
  "aggressor": "person in a dark jacket",
  "victim": "person in a dark blue long-sleeve shirt",
  "environment": "outdoor parking lot",
  "bystanders": ["person in white shirt"]
}
```

## Requirements

- Python 3.10+
- PyTorch 2.0+
- CUDA-capable GPU (H100 recommended)
- SLURM cluster (for batch submission; optional for direct Python usage)
- `pip install -r requirements.txt`
- Flash Attention 2 (optional but recommended): `pip install flash-attn --no-build-isolation`

## Citation

```bibtex
@inproceedings{
baker2026abench,
title={A\${\textasciicircum}3\$Bench: Compositional Reasoning over Aggressive Interactions in Videos},
author={Austin C Baker and Raiyaan Abdullah and Daniel Zeev Yoffe and Shruti Vyas and Yogesh S Rawat},
booktitle={The Fortieth Annual Conference on Neural Information Processing Systems Evaluations and Datasets Track},
year={2026},
url={https://openreview.net/forum?id=iWKda5S9fT}
}
```
