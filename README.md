Predicting Scale-Up of Metal-Organic Framework Syntheses with Large Language Models
============================================================================

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![OpenAI](https://img.shields.io/badge/OpenAI-gpt--4%20%7C%20gpt--5-412991?logo=openai&logoColor=white)](https://platform.openai.com/)
![Last Commit](https://img.shields.io/github/last-commit/zzhenglab/MOF-Scaleup?color=green)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/zzhenglab/MOF-Scaleup/pulls/)

This repository accompanies our paper on *Predicting Scale-Up of Metal-Organic Framework Syntheses with Large Language Models*. 
We release the **ScaleMOF dataset**, a literature-mined collection of 3,568 MOF synthesis protocols with scale-up labels,
along with the LLM agentic workflow used to build it and post-train the domain-specific predictive model.



## Ready-to-Use Dataset

The Experimental **Scale-Up MOF (ScaleMOF)** dataset contains 3,568 synthesis protocols mined from MOF literature (Web of Science, 1995–2026). 
Protocols were extracted from two literature pools, 
a scale-up pool (P) and a general synthesis pool (U),
and organized into four label classes:

| Label | Description | Count | % |
|-------|-------------|-------|---|
| **P_s** | Strong positives (explicit scale-up evidence) | 468 | 13.1% |
| **P_a** | Auxiliary positives (matched by MOF identity) | 255 | 7.1% |
| **U** | Unlabeled (unknown scalability) | 2,684 | 75.2% |
| **N** | Negatives (expert-curated unlikely) | 161 | 4.5% |

Protocols are split by paper-level group identifiers (70:15:15) to prevent data leakage.

See [`synthesis_protocols_dataset.xlsx`](synthesis_protocols_dataset.xlsx) for directly re-use.



---

## Benchmark Baselines and Results

See [`eval/README.md`](eval/README.md) for full results and evaluation scripts.

---



## Installation

To re-use our workflow, please first follow the deployment instructions.

```bash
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
