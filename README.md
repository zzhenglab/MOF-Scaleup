Predicting Scale-Up of Metal-Organic Framework Syntheses with Large Language Models
============================================================================

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![OpenAI](https://img.shields.io/badge/OpenAI-gpt--4%20%7C%20gpt--5-412991?logo=openai&logoColor=white)](https://platform.openai.com/)
![Last Commit](https://img.shields.io/github/last-commit/zzhenglab/MOF-Scaleup?color=green)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/zzhenglab/MOF-Scaleup/pulls/)

This repository accompanies our paper *Predicting Scale-Up of Metal-Organic Framework Syntheses with Large Language Models*.
We release the **ScaleMOF dataset** (3,568 MOF synthesis protocols with scale-up labels), the LLM agentic
extraction workflow, and a positive-unlabeled (PU) learning pipeline that fine-tunes GPT-4.1 to predict
scale-up plausibility with **93.5% balanced accuracy** on the gold benchmark.

> **Downstream users:** You do **not** need to re-run Stage 1 (PDF extraction).
> Start directly from [`synthesis_protocols_dataset.xlsx`](synthesis_protocols_dataset.xlsx)
> and run `mof-scaleup prepare` → `mof-scaleup finetune` → `mof-scaleup score`.


---

## ScaleMOF Dataset

The dataset contains **3,568 MOF synthesis protocols** mined from Web of Science (1995–2026),
organized into four label classes:

| Label | Description | Count | % |
|-------|-------------|-------|---|
| **P_s** | Strong positives — explicit scale-up evidence (gram-scale product mass) | 379 | 10.6% |
| **P_a** | Auxiliary positives — small-scale preparation of a MOF shown to be scalable elsewhere | 344 | 9.6% |
| **U** | Unlabeled — unknown scalability | 2,684 | 75.2% |
| **N** | Negatives — expert-curated protocols unlikely to scale | 161 | 4.5% |

**Split design** (paper-level 70 / 15 / 15 to prevent data leakage):

| File | Contents | n |
|------|----------|---|
| `out/train_pu.jsonl` | PU training set (P_s + P_a + U; N withheld) | 2,420 |
| `out/val_gold_pn.jsonl` | Gold validation (P_s vs N) | 118 |
| `out/test_gold_pn.jsonl` | Gold test (P_s vs N) | 132 |
| `out/val_deploy_pu.jsonl` | Deployment validation (P_a vs U) | 448 |
| `out/test_deploy_pu.jsonl` | Deployment test (P_a vs U) | 450 |

> **Note on N allocation (revision update):** N examples are partitioned independently (50/50 into
> val/test gold) rather than through the paper-group split, ensuring all 161 negative examples
> contribute to evaluation. See `docs/reproducibility/` for full methodological details.

See [`synthesis_protocols_dataset.xlsx`](synthesis_protocols_dataset.xlsx) for direct re-use.

---

## LLM Roles in the Pipeline

Two distinct LLMs are used at separate stages:

| Stage | Model | Purpose |
|-------|-------|---------|
| Stage 1 — Extraction | **GPT-5.4** (`gpt-5.1-preview`) | Extracts structured synthesis protocols from PDFs |
| Stage 3 — Fine-tuning | **GPT-4.1** (base) | Fine-tuned on `train_pu.jsonl` → ScaleMOF classifier |

All planner-generated resources (PDF focus keywords, solvent aliases, versioned prompts) are
released in this repository so downstream reproduction does not require re-running Stage 1.
See [`docs/reproducibility/MODEL_ROLES.md`](docs/reproducibility/MODEL_ROLES.md) for details.

---

## Benchmark Results

Full results on revised splits (test_gold n = 132, test_deploy n = 450):

### Gold Benchmark — P_s vs N (n = 132)

| Method | Bal. Acc. | 95% CI | F1 | MCC | AUROC |
|--------|-----------|--------|----|-----|-------|
| LR (Embedding ML) | 72.3% | [65.1, 79.3] | 62.3% | 54.6% | 87.4% |
| RF (Embedding ML) | 65.1% | [58.8, 71.8] | 47.1% | 43.8% | 92.6% |
| BERT (fine-tuned) | 85.3% | [79.0, 90.6] | 81.4% | 68.8% | 95.4% |
| GPT-4.1 (zero-shot) | 69.2% | [62.1, 77.4] | 58.5% | 44.1% | 78.2% |
| GPT-5.1 (zero-shot) | 70.4% | [62.4, 78.1] | 62.4% | 42.7% | 78.0% |
| **(Ours) ScaleMOF** | **93.5%** | **[89.1, 97.6]** | **92.8%** | **88.9%** | **97.7%** |

### Deployment Benchmark — P_a vs U (n = 450)

| Method | ROC-AUC | AP | 95% CI (AP) | P@10 |
|--------|---------|----|-------------|------|
| LR (Embedding ML) | 95.0% | 69.9% | [58.8, 83.3] | 60% |
| RF (Embedding ML) | 97.5% | 84.1% | [74.9, 91.4] | 90% |
| BERT (fine-tuned) | 94.6% | 75.5% | [64.8, 84.9] | 90% |
| GPT-4.1 (zero-shot) | 66.3% | 30.6% | [21.4, 40.9] | 80% |
| GPT-5.1 (zero-shot) | 70.6% | 24.6% | [18.5, 32.0] | 40% |
| **(Ours) ScaleMOF** | **96.9%** | **84.5%** | **[75.6, 92.9]** | **70%** |

> Bootstrap CI: n = 1,000 resamples of test-set predictions (seed = 7). No model retraining.
> See [`out/all_models_with_ci.csv`](out/all_models_with_ci.csv) for all 19 baselines.
> See [`eval/README.md`](eval/README.md) for full evaluation scripts.

---

## Installation

```bash
pip install -e .
```

Or install dependencies directly:

```bash
pip install openai pandas numpy scikit-learn pydantic openpyxl pypdf
```

**Requirements:** Python ≥ 3.10 · `OPENAI_API_KEY` environment variable

---

## Quick Start (Downstream Reproduction — No API needed for Stage 1)

```bash
# Stage 2: Generate JSONL splits from the released dataset
mof-scaleup prepare --data-path synthesis_protocols_dataset.xlsx --out-dir out

# Stage 3: Fine-tune (requires OPENAI_API_KEY)
mof-scaleup finetune --train-file out/train_pu.jsonl

# Stage 4: Score and evaluate (use released model ID or your own)
mof-scaleup score \
    --model-id ft:gpt-4.1-2025-04-14:deep-synthesis-lab:scale-up-score:DR7MY0RW \
    --data-dir out
```

---

## Full Pipeline (Including Stage 1 PDF Extraction)

```bash
# Stage 1: Extract from PDFs (GPT-5.4; skip if using released dataset)
mof-scaleup extract path/to/papers/ --excel-out synthesis_protocols_dataset.xlsx

# Stages 2–4: as above
```

For stage-by-stage details, see the [Development Documentation](src/mof_scaleup/docs/DEVELOPMENT.md).

---

## Repository Structure

```
Resub-MOFScale/
├── synthesis_protocols_dataset.xlsx   # ScaleMOF dataset (start here)
├── out/
│   ├── *.jsonl                        # Train/val/test splits (JSONL)
│   ├── prepared_protocols_with_split.xlsx
│   └── all_models_with_ci.csv        # Final benchmark table with 95% CI
├── src/mof_scaleup/
│   ├── data/                          # Stage 1: PDF extraction
│   │   ├── pdf_config.json            # Planner-generated focus keywords
│   │   └── solvent_aliases.json       # Planner-generated solvent table
│   ├── curate/                        # Stage 2: Label assignment & splitting
│   │   └── split.py                   # Paper-level split with independent N
│   ├── train/                         # Stage 3: Fine-tuning
│   ├── score/                         # Stage 4: PU correction + evaluation
│   └── prompts/
│       ├── extraction_v1.json         # Extraction prompt (GPT-5.4)
│       └── classification_v1.json     # Classification prompt (GPT-4.1)
├── eval/
│   ├── run_baselines.py               # GPT / DeepSeek zero-shot baselines
│   ├── run_classical_baselines.py     # Tabular ML baselines
│   ├── run_embedding_baselines.py     # Embedding ML baselines (new)
│   ├── run_revised_baselines.py       # All baselines on revised splits
│   ├── run_dl_baselines.py            # BiLSTM / BERT baselines
│   └── README.md                      # Evaluation details
├── docs/
│   └── reproducibility/
│       ├── MODEL_ROLES.md             # Which LLM does what
│       ├── source_dois.csv            # DOI list for all 940 source papers
│       └── GIT_COMMIT_CHECKLIST.md
├── check_r1m5_reproducibility.py      # Reproducibility audit script
└── pyproject.toml
```

---

## License

MIT License — see [LICENSE](LICENSE) for details.

pip install -e .
```

Or install dependencies directly:

```bash
pip install openai pandas numpy scikit-learn pydantic openpyxl pypdf
```

#### Requirements

- Python >= 3.10
- OpenAI API key (set `OPENAI_API_KEY` environment variable)
- Dependencies: `openai`, `pandas`, `numpy`, `scikit-learn`, `pydantic`, `openpyxl`, `pypdf`




## Quick Start

Developers can find implementation details in the [Development Documentation](src/mof_scaleup/docs/DEVELOPMENT.md).

### End-to-end running

All four stages can be chained with `mof-scaleup run`:

```bash
# Full run from raw PDFs
mof-scaleup run --pdf-dir P_paper_set_sample/

# Resume from prepare onwards (PDFs already extracted)
mof-scaleup run --skip-extract

# Skip straight to evaluation with an existing fine-tuned model
# (--model-id implies --skip-finetune)
mof-scaleup run --skip-extract --skip-prepare \
    --model-id ft:gpt-4.1-...:your-org:scale-up-score:XXXXXXXX
```

For more personalized setting, see the following stage-wise examples.

---

### Stage 1: Data Engineering

Extract synthesis protocols from PDFs (`data.pdf` → `data.agent` → `data.schema`):

```bash
export OPENAI_API_KEY="sk-..."

mof-scaleup extract path/to/paper/samples/ \
    --excel-out mof_scaleup_extraction.xlsx \
    --json-out-dir mof_scaleup_json \
    --concurrency 10
```

A small sample of P-labeled papers is provided in `P_paper_set_sample/` for testing.
On schema validation failure the agent appends the error to the conversation and retries (self-correction).

> To reproduce paper results, check directly the provided ScaleMOF dataset at `synthesis_protocols_dataset.xlsx` — skip Stage 1 .



### Stage 2: Ground Truth Defining

Assign P_s / P_a / U / N labels (`curate.label`) and split into train/val/test JSONL files (`curate.split`, paper-level 70/15/15):

```bash
mof-scaleup prepare \
    --data-path synthesis_protocols_dataset.xlsx \
    --out-dir out \
    --seed 42
```

**Out:**
| File | Contents |
|------|----------|
| `out/train_pu.jsonl` | Training set (P_s + P_a + U; N withheld) |
| `out/val_gold_pn.jsonl` / `out/test_gold_pn.jsonl` | Gold benchmark (P_s vs N) |
| `out/val_deploy_pu.jsonl` / `out/test_deploy_pu.jsonl` | Deployment benchmark (P_a vs U) |



### Stage 3: LLM Post Finetuning

Upload `out/train_pu.jsonl` and create a fine-tuning job on `gpt-4.1` ([OpenAI fine-tuning API](https://platform.openai.com/docs/guides/fine-tuning)):

```bash
mof-scaleup finetune --train-file out/train_pu.jsonl
```

Polls until the job finishes and prints the model ID. To monitor an existing job:

```bash
mof-scaleup finetune --job-id ftjob-abc123
```

The model is trained to output a single `P` or `U` token; logprob of `P` is used as the raw scalability score.



### Stage 4: Output and Evaluation

Apply PU correction + Platt scaling + threshold selection, then write scored CSVs and metrics tables:

```bash
mof-scaleup score \
    --model-id ft:gpt-4.1-...:your-org:scale-up-score:XXXXXXXX \
    --data-dir out
```

Outputs land in timestamped `out/eval_outputs_*/` and `out/eval_tables_*/` directories.
See [`eval/README.md`](eval/README.md) for full details and key results.

The fine-tuned model outputs one single token — `P` (scalable) or `U` (unknown) — along with its top logprobs.
After `ScoringPipeline.transform()`, three calibrated columns are appended to each scored CSV:

| Column | Description |
|--------|-------------|
| `raw_q` | Raw `prob_P` from the model |
| `pu_score` | PU-corrected probability: `prob_P / c_hat`, clipped to [0, 1] |
| `final_score` | Platt-scaled score (or `pu_score` if Platt is disabled) |

For zero-shot baseline comparisons:

```bash
python eval/run_baselines.py --data-dir out --models gpt-4.1 gpt-5.1
```






## Python API

```python
from mof_scaleup.data   import run_extraction    # Stage 1 — PDF → Excel/JSON
from mof_scaleup.curate import prepare_dataset   # Stage 2 — labels + JSONL splits
from mof_scaleup.train  import run_finetune      # Stage 3 — upload + fine-tune + poll
from mof_scaleup.score  import run_evaluation    # Stage 4 — inference + calibration + metrics

run_extraction("path/to/pdfs", excel_out="extraction.xlsx")
prepare_dataset("synthesis_protocols_dataset.xlsx", out_dir="out")
job_id = run_finetune("out/train_pu.jsonl", poll=False)
# ... wait for job, then:
run_evaluation(data_dir="out", model_id="ft:gpt-4.1-...:your-org:scale-up-score:XXXXXXXX")
```

`run_evaluation` is defined in `src/mof_scaleup/score/evaluate.py` and
orchestrates inference, PU correction, Platt scaling, and all metrics tables.
It is the same function called by `mof-scaleup score` and `eval/evaluate_finetuned.py`.

For lower-level access to the calibration pipeline after predictions are already saved:

```python
from mof_scaleup.score import ScoringPipeline

import pandas as pd
val_df  = pd.read_csv("out/eval_outputs_.../val_gold_eval.csv")
test_df = pd.read_csv("out/eval_outputs_.../test_gold_eval.csv")

pipe = ScoringPipeline(use_platt=True)
pipe.fit(val_df)                          # fit c_hat + Platt on val_gold
test_df = pipe.transform(test_df)         # adds pu_score, platt_score, pred_binary
print(pipe.gold_metrics(test_df))
```




## License and Citation

This project is licensed under the MIT License - see [LICENSE](LICENSE) for details.


If you use our ScaleMOF dataset or workflow in your research or re-development, please cite:

```bibtex
@article{ScaleMOF2026,
  title={Predicting Scale-Up of Metal-Organic Framework Syntheses with Large Language Models},
  journal={arXiv},
  doi={https://doi.org/10.48550/arXiv.2604.20899},
  year={2026}
}
```
