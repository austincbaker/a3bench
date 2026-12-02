# Phase 1: SFT Baseline Training

Fine-tune InternVL2.5-8B on the benchmark questions using LoRA (Low-Rank Adaptation).

## Overview

**Goal:** Establish a baseline by supervised fine-tuning on direct answers (no reasoning chains yet).

**Duration:** Weeks 1-3

**Compute:** 1 node (4x A100 80GB), ~24-48 hours

## Pipeline

### 1. Regenerate Benchmark
```bash
python -m train_model.sft.regenerate_benchmark
```

**Input:** `annotations.json` (existing)

**Output:** `train_model/data/generated_questions.json`

- Regenerates the benchmark using improved distractor builders
- `compound_aggressor_victim`: local bystander pool + role reversal (7/7 in-cast)
- `compound_aggressor_action_victim`: bystander injection + role reversal (6/7 in-cast)
- `sequence_verification`: bystander swaps (7/7 in-cast)
- Target: ~5-6 primary questions per video

### 2. Format SFT Data
```bash
python -m train_model.sft.format_data
```

**Input:** `train_model/data/generated_questions.json`, `annotations.json`

**Outputs:**
- `train_model/data/sft_train.json` (20%)
- `train_model/data/sft_val.json` (0% by default)
- `train_model/data/sft_test.json` (80%)

**Format:** Each example contains:
```json
{
  "video_name": "punch_facebook_001.mp4",
  "question_type": "compound_aggressor_victim",
  "question_index": 0,
  "is_trick": false,
  "video_context": "Aggressor: person in black shirt\nVictim: person in dark shirt\n...",
  "prompt": "Who was the aggressor and who was the victim?",
  "correct_answer": "Aggressor: person in black shirt; Victim: person in dark shirt",
  "all_answers": [...],
  "correct_index": 2
}
```

- **Stratified split:** Balanced distribution by question type across train/val/test
- **Phase 1 format:** Direct answers (no CoT yet; Phase 2 adds reasoning chains)

### 3. Train SFT Model
```bash
python -m train_model.sft.train --config train_model/configs/sft.yaml
```

**Model:** InternVL2.5-8B + LoRA (rank 8)

**Training Config:**
- LoRA rank: 8, alpha: 16, dropout: 0.05
- Target modules: InternLM2 attention/MLP layers and the vision-text projector
- Learning rate: 2e-4, warmup: 200 steps
- Batch size: 1 per GPU, gradient accumulation: 8
- Two epochs; save every 500 steps
- No-validation mode under the default 20/0/80 split

**Output:** `train_model/models/sft/` (best checkpoint + training logs)

### 4. Evaluate
```bash
python -m train_model.eval.run_evaluation \
  --config train_model/configs/eval.yaml
```

**Metrics:**
- Overall accuracy (exact match on answer)
- Per-question-type breakdown
- Trick vs non-trick performance

## Running the Current Pipeline

```bash
python -m train_model.sft.regenerate_benchmark
python -m train_model.sft.format_data --force
python -m train_model.common.frame_cache --config train_model/configs/base.yaml
python -m train_model.sft.train --config train_model/configs/sft.yaml
```

Run these commands in sequence from the repository root.

## Outputs

After Phase 1:
- **Checkpoint:** `train_model/models/sft` (best model + LoRA weights)
- **Evaluation:** `train_model/eval/results.json` plus detailed per-question output
- **Training data:** `train_model/data/sft_{train,val,test}.json` (reused in Phases 2-3)

## Next Steps (Phase 2)

Phase 2 will:
1. Generate CoT reasoning chains with the local InternVL2.5-8B teacher for eligible questions
2. Augment training data with reasoning chains
3. Fine-tune Phase 1 checkpoint on mixed data (CoT for compounds, direct for simple)

See the root `README.md` and `train_model/cot/` for the current CoT and DoT pipelines.
