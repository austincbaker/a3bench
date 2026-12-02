# A³Bench: Compositional Reasoning over Aggressive Interactions in Videos

[![Paper](https://img.shields.io/badge/arXiv-2611.24762-b31b1b.svg)](https://arxiv.org/abs/2611.24762v1)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-A3Bench-yellow)](https://huggingface.co/datasets/A3Bench/aggressive-behavior-videos)
[![Project Page](https://img.shields.io/badge/Project-Page-blue)](https://a3bench.github.io/a3bench/)

Official code and dataset for **A³Bench: Compositional Reasoning over Aggressive Interactions in Videos**.

**Authors:** Austin C Baker\*, Raiyaan Abdullah\*, Daniel Zeev Yoffe, Shruti Vyas, and Yogesh S Rawat<br>
\* Joint first authors

🎉 September 24, 2026: Our work was accepted to the NeurIPS 2026 Evaluations and Datasets Track.

A³Bench evaluates whether multimodal models can identify aggressive actions, distinguish aggressors from victims and bystanders, and bind the correct action to the correct participants.

## 1. Annotations

[`annotations.json`](annotations.json) is the source annotation file for the paper benchmark. It contains **2,683 video clips** covering **17 aggressive actions plus the non-aggressive `none` control**.

Each entry describes the clip and its participant roles:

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

[`dataset.json`](dataset.json) groups clips by source video so related clips can remain in the same train/test partition when preparing fine-tuning data.

The video files are not stored in this Git repository. Place them in `videos/`, or pass another video directory to the evaluation commands.

## 2. Question Generation

[`generate_questions_local.py`](generate_questions_local.py) converts the annotations into multiple-choice questions without loading a model or GPU.

Install the benchmark dependencies and generate a fresh question file:

```bash
pip install -r requirements.txt

python generate_questions_local.py annotations.json \
  --output generated_questions.json \
  --num-distractors 7 \
  --hardness-profile frequency_inverted
```

A ready-to-use [`generated_questions.json`](generated_questions.json) is also included in this checkout. It contains:

- **15,004 primary questions** used for the paper benchmark.
- **3,744 secondary questions** for counting and action-location analysis.
- **18,748 questions total**.

You can use this file directly for evaluation, or generate additional variants with different distractor profiles, random seeds, or samples:

```bash
# Quick prototype on 20 videos
python generate_questions_local.py annotations.json \
  --output questions_sample.json \
  --sample 20 \
  --seed 42

# Generate an easier distractor set
python generate_questions_local.py annotations.json \
  --output questions_easy.json \
  --hardness-profile easy

# Split a large output into three independently evaluable files
python generate_questions_local.py annotations.json \
  --output questions.json \
  --split 3
```

Question generation is implemented in [`prompt_generator/`](prompt_generator/):

- `templates.py`: question types and answer construction.
- `distribution.py`: per-video category allocation.
- `answer_bank.py`: reusable action, participant, and environment pools.
- `mutations.py`: role reversals, wrong actions, wrong participants, and other targeted distractors.
- `hardness.py`: easy, balanced, hard, custom, and frequency-inverted recipes.
- `frequency_inverted.py`: frequency-saturated detailed-question construction.

The nine primary paper subcategories are organized into three tiers:

| Tier | Question subcategories |
|---|---|
| Basic | Primary Action, Role Identification, Aggressor Identification, Victim Recognition |
| Compound | Action + Aggressors, Action + Victims, Aggressor + Victim |
| Detailed | Aggressor + Action + Victim, Sequence Verification |

## 3. Evaluation

The evaluation stack is under [`prompt_generator/evaluation/`](prompt_generator/evaluation/). It provides video frame extraction, model-family loaders, checkpointing, single-GPU evaluation, and multi-GPU evaluation.

### Single GPU

```bash
python -m prompt_generator.evaluation.run_evaluation \
  annotations.json videos/ \
  --model-path qwen-7b \
  --questions-json generated_questions.json \
  --output-dir results/qwen-7b
```

### Multiple GPUs

```bash
python -m prompt_generator.evaluation.parallel_runner \
  annotations.json videos/ \
  --model-path qwen-7b \
  --questions-file generated_questions.json \
  --num-gpus 4 \
  --output-dir results/qwen-7b
```

Evaluation checkpoints can be resumed. Add `--no-resume` to start over.

### Paper models

The paper evaluates 17 configurations. Shortcuts are shown only when they are currently registered in [`registry.py`](prompt_generator/evaluation/model_loader/registry.py).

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

Models without a shortcut require a full model path, a prompting variant, or an external API implementation.

<!-- TRAINING_PIPELINE_START

## 4. Training Pipeline

[`train_model/`](train_model/) contains an experimental InternVL2.5-8B adaptation pipeline:

```text
annotations + generated questions
              |
              v
        format SFT splits
              |
              v
     SFT LoRA baseline
              |
              v
    generate CoT/DoT chains
              |
              v
       CoT-SFT adapter
              |
              v
   preference-pair extraction
              |
              v
          DPO adapter
              |
              v
       stage evaluation
```

Install the additional training dependencies:

```bash
pip install -r train_model/requirements.txt
```

The primary commands are:

```bash
# Rebuild and format training data
python -m train_model.sft.regenerate_benchmark
python -m train_model.sft.format_data --force

# Cache video frames and train the SFT adapter
python -m train_model.common.frame_cache --config train_model/configs/base.yaml
python -m train_model.sft.train --config train_model/configs/sft.yaml

# Generate reasoning chains and continue CoT-SFT
python -m train_model.cot.generate_chains
python -m train_model.cot.train --config train_model/configs/cot.yaml

# Build preference pairs, train DPO, and compare stages
python -m train_model.dpo.extract_pairs
python -m train_model.dpo.train --config train_model/configs/dpo.yaml
python -m train_model.eval.run_evaluation --config train_model/configs/eval.yaml
```

### Exact CoT reasoning prompt

The default generator in [`train_model/cot/generate_chains.py`](train_model/cot/generate_chains.py) uses InternVL2.5-8B as a local teacher. Eligible question types receive a two-stage prompt.

Stage 1 asks the teacher to produce a visual five-step chain:

```text
You are analyzing a video of an aggressive interaction. Generate a step-by-step reasoning chain to answer the question based purely on the visual evidence.

Question: {question}
Options:
A) {option_a}
B) {option_b}
...

Provide your reasoning in the following format:
1. Identify key people and their roles in the video based on what you see
2. Describe the actions taking place
3. Note any relevant environmental details
4. Determine the answer step-by-step
5. Final answer: give the single option letter (A, B, C, ...) followed by a period.

Keep each step concise and grounded strictly in the visual evidence.
```

Stage 2 supplies the annotation and correct option to refine that chain:

```text
You are an expert video analyst refining a reasoning chain.

Original visual reasoning:
{stage1_chain}

Ground Truth Annotation:
{video_context}

Question: {question}
Options:
A) {option_a}
B) {option_b}
...
Correct Answer: {correct_letter}) {correct_answer}

Please review your original visual reasoning. Update it so that it leads logically to the correct answer, but maintain your original visual descriptions of the people and environment where accurate. Do not simply copy the ground truth text; integrate the ground truth facts naturally into your visual step-by-step format. The final step MUST conclude with the single option letter that matches the correct answer, e.g. "Final answer: {correct_letter}."

Provide the final corrected reasoning chain in the same 5-step format.
```

Chains are accepted only if they are at least 50 characters long and their final detected option letter matches `correct_index`. Failed or rejected chains remain direct-answer examples.

The optional [`generate_chains_dot.py`](train_model/cot/generate_chains_dot.py) implements the Dream-of-Thoughts variant used in the paper. It generates and selects multiple candidates through:

1. Scene description.
2. Aggressor/victim/bystander assignment.
3. Composed five-step reasoning.
4. Ground-truth refinement using the same Stage 2 prompt above.

The intended CoT-SFT assistant target is:

```text
Reasoning:
{reasoning_chain}

Answer: {correct_letter}) {correct_answer}
```

> **Current wiring note:** the chain generators save accepted chains as `reasoning_chain`, while `VideoSFTDataset` currently reads `reasoning`. Until those fields are aligned, `train_model/cot/train.py` will not include the generated chain in its assistant target. The DPO extraction stage does explicitly read `reasoning_chain`.

TRAINING_PIPELINE_END -->

## Repository Layout

```text
a3bench/
├── annotations.json
├── dataset.json
├── generated_questions.json
├── generate_questions_local.py
├── prompt_generator/
│   ├── question generation and distractors
│   └── evaluation and model loaders
└── train_model/
    ├── configs/
    ├── common/
    ├── sft/
    ├── cot/
    ├── dpo/
    └── eval/
```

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
