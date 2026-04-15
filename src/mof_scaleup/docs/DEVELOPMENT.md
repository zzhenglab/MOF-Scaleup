# Developer Reference — `mof_scaleup` Package

The `mof_scaleup` package (`src/mof_scaleup/`) fully implements the agentic pipeline for MOF synthesis scalability prediction described in the paper.

**Input:** PDF papers (main text + SI)  
**Output:** calibrated scalability score per synthesis protocol  


---

## Codebase Overview

```
src/mof_scaleup/
├── cli.py          # Command line entry point (mof-scaleup extract / prepare / finetune)
├── __main__.py     # Python -m mof_scaleup entry point
├── data/           # Stage 1: Data Engineering - PDF parsing and LLM structured extraction
├── curate/         # Stage 2: Label definition and dataset partitioning
├── train/          # Stage 3: GPT Post fine-tuning task management
└── score/          # Stage 4: Inference, calibration, and evaluation metrics
```




## Module Descriptions

### `data/` — Literature Extraction

Extracts MOF synthesis schemes from PDF papers and outputs structured Excel/JSON.

| File | Description |
|------|------|
| `pdf.py` | Reads PDFs, performs Unicode normalization, and intelligently truncates by keywords (preserving paragraphs such as experimental, solvothermal, and gram-scale) |
| `schema.py` | Pydantic data model (`ArticleExtraction` → `SynthesisRecord`); solvent alias normalization (30+ entries); automatic calculation of metal:ligand molar ratio |
| `agent.py` | `ExtractionAgent`: Multi-round LLM extraction; appends error messages to the dialogue for automatic retry when verification fails (up to 3 times); supports both OpenAI and Anthropic backends. `run_extraction()` is the entry point for concurrent batch processing.
| `prompts.py` | System prompts and user templates (specifies to extract only the original solvothermal/hydrothermal synthesis, ignoring modified experiments).

### `curate/` — Labels and Classification

Defines four types of labels and generates training/evaluation JSONL files.

| File | Description |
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

Performs a calibration on the model's raw logprob, calculating classification and ranking metrics.

| File | Description |
|------|------|
| `evaluate.py` | `run_evaluation()`: async inference on all four JSONL splits → fits `ScoringPipeline` on val_gold → scores all splits → writes metrics tables and bootstrap CIs; also defines `DEFAULT_MODEL_ID`. This is the finetune-iteration eval entry point shared by `mof-scaleup score` and `eval/evaluate_finetuned.py`. |
| `metrics.py` | logprob extraction (P(P) / P(U)); gold benchmark metrics (balanced accuracy, MCC, ROC-AUC, etc.); deployment ranking metrics (AP, precision@k, per-paper MRR); bootstrap confidence intervals |
| `pipeline.py` | `ScoringPipeline`: ①PU correction (`prob_P / c_hat`) → ②Platt scaling (sigmoid fitting) → ③Optimal decision threshold (grid search, maximizing balanced accuracy); `fit()` fits on val_gold, `transform()` adds `raw_q / pu_score / final_score` columns |
| `runner.py` | `AsyncEvalRunner`: concurrent inference infrastructure, supports retries; `make_call_kwargs()` sets model-type parameters such as `logprobs` and `reasoning_effort` |

### `cli.py` — Command Line Interface

Five subcommands:

```
mof-scaleup extract     # Calls data.agent.run_extraction()
mof-scaleup prepare     # Calls curate.split.prepare_dataset()
mof-scaleup finetune    # Calls train.finetune.run_finetune() + poll_job()
mof-scaleup score       # Calls score.evaluate.run_evaluation()
mof-scaleup run         # End-to-end chain all four stages; --skip-extract / --skip-prepare /
                        # --skip-finetune / --model-id to resume from any stage
```