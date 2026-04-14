# `src/` — Source Code Module Description

`src/` (package name `mof_scaleup`) implements a complete four-stage pipeline from PDF documents to a calibrated scoring model, consisting of 5 sub-modules.

---

## Codebase Overview

```
src/mof_scaleup/
├── cli.py          # Command line entry point (mof-scaleup extract / prepare / finetune)
├── __main__.py     # Python -m mof_scaleup entry point
├── data/           # Stage 1: Data Engineering - PDF parsing and LLM structured extraction
├── curate/         # Stage 2: Label definition and dataset partitioning
├── train/          # Stage 3: GPT Post fine-tuning task management
└── score/          # Stage 4: Evaluation metrics and score calibration
```




## Module Descriptions

### `data/` — Literature Extraction

Extracts MOF synthesis schemes from PDF papers and outputs structured Excel/JSON.

| Files | Functions |
|------|------|
| `pdf.py` | Reads PDFs, performs Unicode normalization, and intelligently truncates by keywords (preserving paragraphs such as experimental, solvothermal, and gram-scale) |
| `schema.py` | Pydantic data model (`ArticleExtraction` → `SynthesisRecord`); solvent alias normalization (30+ entries); automatic calculation of metal:ligand molar ratio |
| `agent.py` | `ExtractionAgent`: Multi-round LLM extraction; appends error messages to the dialogue for automatic retry when verification fails (up to 3 times); supports both OpenAI and Anthropic backends. `run_extraction()` is the entry point for concurrent batch processing.
| `prompts.py` | System prompts and user templates (specifies to extract only the original solvothermal/hydrothermal synthesis, ignoring modified experiments).

### `curate/` — Labels and Classification

Defines four types of labels and generates training/evaluation JSONL files.

| Files | Functions |
|------|------|
| `label.py` | Label mapping: P_s (strong positives), P_a (auxiliary positives), U (unlabeled), N (negatives) → training labels P / U; `build_user_payload()` serializes table rows into model input JSON |
| `split.py` | Stratified partitioning by paper ID (70/15/15), outputting 5 JSONLs: `train_pu`, `val/test_gold_pn`, `val/test_deploy_pu` |
| `prompts.py` | Classification system prompts (the model only outputs a single `P` or `U` token) |

**Training set design:** N labels do not participate in training; a positive-unlabeled (PU) learning strategy is used.

### `train/` — Fine-tuning

| File | Function |
|------|------|
| `finetune.py` | `run_finetune()`: Uploads JSONL → Creates an API LLM fine-tuning task (default base model `gpt-4.1`) → Polls until completion and prints the model ID |

### `score/` — Evaluation and Calibration

Performs a three-step calibration on the model's raw logprob, calculating classification and ranking metrics.

| Files | Functions |
|------|------|
| `metrics.py` | logprob extraction (P(P) / P(U)); gold benchmark metrics (balanced accuracy, MCC, ROC-AUC, etc.); deployment ranking metrics (AP, precision@k, per-paper MRR); bootstrap confidence intervals |
| `pipeline.py` | `ScoringPipeline`: ①PU correction (`prob_P / c_hat`) → ②Platt scaling (sigmoid fitting) → ③Optimal decision threshold (grid search, maximizing balanced accuracy); `fit()` fits on val_gold, `transform()` adds `pu_score / platt_score / pred_binary` columns |
| `runner.py` | `AsyncEvalRunner`: concurrent inference infrastructure, supports retries; `make_call_kwargs()` sets by model type Parameters such as `logprobs` and `reasoning_effort` |

### `cli.py` — Command Line

Three subcommands:

```python
mof-scaleup extract     # Calls data.agent.run_extraction()
mof-scaleup prepare     # Calls curate.split.prepare_dataset()
mof-scaleup finetune    # Calls train.finetune.run_finetune()
```