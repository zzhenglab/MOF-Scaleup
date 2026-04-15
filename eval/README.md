# Evaluation scripts

Scripts for benchmarking the fine-tuned GPT-4.1 model and all comparison
baselines on the two benchmarks reported in the paper.
All scripts read JSONL splits produced by `mof-scaleup prepare` from a shared
data directory (`--data-dir`, default: `out`).

> **Workflow split**
>
> * **Finetune-iteration eval** (inference + calibration + metrics) lives in
>   `src/mof_scaleup/score/evaluate.py` and is invoked via `mof-scaleup score`
>   or `python eval/evaluate_finetuned.py`.  Run this after each checkpoint to
>   check model quality.
> * **Post-prediction bench comparison** (baseline scripts below) load
>   pre-exported scored CSVs and are self-contained — no API calls required
>   once predictions are saved.

---

## Scripts overview

| Script | What it does | Dependencies |
|---|---|---|
| `evaluate_finetuned.py` | Thin CLI wrapper — calls `mof_scaleup.score.run_evaluation` (inference + ScoringPipeline) | OpenAI API · `OPENAI_API_KEY` |
| `run_classical_baselines.py` | Random · Stratified · Majority · Rule-water · Rule-composite · LR · RF · GB | `scikit-learn pandas numpy` |
| `run_dl_baselines.py` | BiLSTM (char-level) · BERT (fine-tuned) | `torch transformers` · GPU recommended |
| `run_oss_llm_baselines.py` | LLaMA-3-8B (zero-shot, local GPU) | `transformers accelerate` · GPU ≥ 16 GB |
| `run_baselines.py` | GPT-4.1 · GPT-5.1 · DeepSeek-V3.2 (zero-shot, API) | OpenAI-compatible async API |



## Benchmark results

### Gold benchmark — P_s vs N (n = 73)

| Method | Bal. Acc. | F1 | MCC | ROC-AUC |
|---|---|---|---|---|
| Random | 50.1% | 53.9% | 0.3% | 48.7% |
| Stratified random | 49.8% | 30.7% | −0.6% | 48.7% |
| Majority class | 50.0% | 0.0% | 0.0% | 50.0% |
| Rule: water solvent | 39.2% | 62.9% | −28.5% | 39.2% |
| Rule: composite heuristic | 58.7% | 72.2% | 19.2% | 78.0% |
| Logistic Regression | 64.8% | 45.6% | 37.8% | 88.0% |
| Random Forest | 66.5% | 52.5% | 38.1% | 93.2% |
| Gradient Boosting | 65.9% | 48.3% | 39.5% | 94.9% |
| BiLSTM (char-level) | 79.0% | 75.0% | 58.3% | 91.1% |
| BERT (fine-tuned) | 77.2% | 74.0% | 54.5% | 90.1% |
| LLaMA-3-8B (zero-shot) | 43.6% | 17.9% | −16.9% | 36.0% |
| DeepSeek-V3.2 (zero-shot) | 67.0% | 50.8% | 41.3% | 67.0% |
| GPT-4.1 (zero-shot) | 77.6% | 77.3% | 54.5% | 81.1% |
| GPT-5.1 (zero-shot) | 78.5% | 74.3% | 57.8% | 89.2% |
| **(Ours)** | **91.4%** | **93.2%** | **82.8%** | **95.8%** |

### Deployment benchmark — P_a vs U (n = 367)

| Method | ROC-AUC | AP | P@10 |
|---|---|---|---|
| Random | 49.8% | 13.4% | 13.7% |
| Stratified random | 49.8% | 13.4% | 13.7% |
| Majority class | 50.0% | 11.7% | — |
| Rule: water solvent | 45.6% | 10.9% | 10.0% |
| Rule: composite heuristic | 77.9% | 40.5% | **80.0%** |
| Logistic Regression | 75.0% | 36.7% | 60.0% |
| Random Forest | 76.5% | 36.3% | 30.0% |
| Gradient Boosting | 78.1% | 31.0% | 40.0% |
| BiLSTM (char-level) | 86.1% | 45.6% | 60.0% |
| BERT (fine-tuned) | 83.5% | 35.5% | 30.0% |
| LLaMA-3-8B (zero-shot) | 37.1% | 8.9% | 0.0% |
| DeepSeek-V3.2 (zero-shot) | 59.3% | 18.3% | 20.0% |
| GPT-4.1 (zero-shot) | 71.0% | 28.2% | 50.0% |
| GPT-5.1 (zero-shot) | 74.7% | 28.7% | 50.0% |
| **(Ours)** | **94.5%** | **65.8%** | **80.0%** |



## `evaluate_finetuned.py`

**Requirements:** `openai pandas` · `OPENAI_API_KEY` env var

Thin CLI wrapper around `mof_scaleup.score.run_evaluation`.
The core inference and calibration logic lives in
`src/mof_scaleup/score/evaluate.py` so it can be reused by the
`mof-scaleup score` command during finetune iteration without going
through this script.

```bash
python eval/evaluate_finetuned.py \
    --model-id "ft:gpt-4.1-2025-04-14:your-org:scale-up-score:XXXXXXXX"
```

| Flag | Default | Description |
|------|---------|-------------|
| `--data-dir` | `out/` (auto-resolved) | Directory containing the JSONL splits |
| `--model-id` | (fine-tuned ID) | Fine-tuned model identifier from OpenAI |
| `--no-platt` | off | Skip Platt scaling |
| `--bootstrap-n` | `1000` | Bootstrap resamples for CI |

**Outputs** (under `out/eval_outputs_<timestamp>/` and `out/eval_tables_<timestamp>/`):

- `*_scored.csv` — per-example scores and logprob debug columns
- `gold_metrics_table.csv` — balanced accuracy, F1, MCC, ROC-AUC
- `gold_test_bootstrap_ci.csv` — 95% bootstrap CIs
- `deploy_metrics_table.csv` — ROC-AUC, AP, Precision@k
- `*_file_metrics.csv` / `*_file_summary.csv` — paper-level deployment metrics
- `run_meta.json` — c_hat, threshold, model ID

Once scored CSVs are saved, use the baseline scripts below to compare
results without re-running inference.



## `run_classical_baselines.py`

**Requirements:** `scikit-learn pandas numpy` (no GPU needed)

Evaluates all non-neural baselines. Three groups share the same
`featurize()` → `StandardScaler` → `predict` pipeline:

- **A — Statistical** (averaged over 100 seeds): Random · Stratified random · Majority class
- **B — Rule-based** (no fitting): Rule: water solvent · Rule: composite heuristic
- **C — Supervised ML**: Logistic Regression · Random Forest · Gradient Boosting

```bash
python eval/run_classical_baselines.py
python eval/run_classical_baselines.py --group B    # rule-based only
python eval/run_classical_baselines.py --group C    # ML only
```

| Flag | Default | Description |
|------|---------|-------------|
| `--data-dir` | `out/` (auto-resolved) | Directory containing JSONL splits |
| `--out-dir` | `out/classical_results/` | Where to write result CSVs |
| `--group` | `ABC` | Which groups to run (any subset of A, B, C) |
| `--n-avg` | `100` | Seeds to average for stochastic baselines |

**Outputs:** `out/classical_results/classical_gold_baselines.csv` · `classical_deploy_baselines.csv`



## `run_dl_baselines.py`

**Requirements:** `torch transformers scikit-learn pandas numpy` · GPU recommended for BERT

Evaluates two neural baselines trained on `train_pu.jsonl` with early
stopping on val_gold ROC-AUC. Both take the linearised protocol text as
input (not the hand-crafted feature matrix).

- **BiLSTM (char-level)**: character embedding + bidirectional LSTM. CPU feasible (~5 min).
- **BERT (fine-tuned)**: freezes all but the last encoder block. GPU strongly recommended.

```bash
python eval/run_dl_baselines.py                # both (GPU recommended)
python eval/run_dl_baselines.py --model lstm   # BiLSTM only (CPU ok)
python eval/run_dl_baselines.py --model bert   # BERT only (GPU)
python eval/run_dl_baselines.py --model bert \
    --bert-name allenai/scibert_scivocab_uncased
```

| Flag | Default | Description |
|------|---------|-------------|
| `--data-dir` | `out/` (auto-resolved) | Directory containing JSONL splits |
| `--out-dir` | `out/dl_results/` | Output directory for CSVs |
| `--model` | `all` | `lstm`, `bert`, or `all` |
| `--bert-name` | `bert-base-uncased` | HuggingFace model ID for BERT |

**Outputs:** `out/dl_results/dl_gold_baselines.csv` · `dl_deploy_baselines.csv`



## `run_oss_llm_baselines.py`

**Requirements:** `torch transformers accelerate pandas numpy` · GPU ≥ 16 GB VRAM

Evaluates **LLaMA-3-8B** zero-shot via local HuggingFace inference.
Soft probabilities come from the first next-token logit over {P, U}.

> **DeepSeek-V3.2** numbers in the paper were obtained via the cloud API
> (`api.deepseek.com`), **not** local HuggingFace inference (which would
> require ~320 GB VRAM). Use `run_baselines.py --models deepseek-chat`
> with `--deepseek-api-key` to reproduce those results.

```bash
python eval/run_oss_llm_baselines.py
python eval/run_oss_llm_baselines.py --load-in-4bit  # 4-bit quant (needs bitsandbytes)
```

| Flag | Default | Description |
|------|---------|-------------|
| `--data-dir` | `out/` (auto-resolved) | Directory containing JSONL splits |
| `--out-dir` | `out/oss_llm_results/` | Output directory for CSVs |
| `--load-in-4bit` | off | 4-bit quantisation via bitsandbytes |

**Outputs:** `out/oss_llm_results/oss_llm_gold_baselines.csv` · `oss_llm_deploy_baselines.csv`



## `run_baselines.py`

**Requirements:** `openai pandas` · `OPENAI_API_KEY` and/or `DEEPSEEK_API_KEY` env vars

Evaluates zero-shot models via OpenAI-compatible APIs.
Each model gets its own `ScoringPipeline` (c_hat + Platt + threshold)
fitted from that model's val_gold predictions.

Supported models:

| Model name | Provider | API key env var |
|---|---|---|
| `gpt-4.1`, `gpt-5.1` | OpenAI | `OPENAI_API_KEY` |
| `deepseek-chat` (= DeepSeek-V3.2) | DeepSeek | `DEEPSEEK_API_KEY` |

```bash
# OpenAI models
python eval/run_baselines.py --models gpt-4.1 gpt-5.1

# DeepSeek via api.deepseek.com
python eval/run_baselines.py --models deepseek-chat \
    --deepseek-api-key $DEEPSEEK_API_KEY

# All three at once
python eval/run_baselines.py \
    --models gpt-4.1 gpt-5.1 deepseek-chat \
    --deepseek-api-key $DEEPSEEK_API_KEY
```

| Flag | Default | Description |
|------|---------|-------------|
| `--data-dir` | `out/` (auto-resolved) | Directory containing JSONL splits |
| `--models` | `gpt-4.1 gpt-5.1` | Space-separated model names |
| `--deepseek-api-key` | `DEEPSEEK_API_KEY` | API key for DeepSeek models |
| `--deepseek-api-base` | `https://api.deepseek.com/v1` | DeepSeek API base URL |
| `--no-platt` | off | Skip Platt scaling |
| `--bootstrap-n` | `1000` | Bootstrap resamples |

**Outputs** (under `out/baseline_compare_<timestamp>/`, auto-resolved):

- `eval_outputs/<model>/` — per-split scored CSVs for each model
- `tables/compare_gold_test.csv` — side-by-side gold metrics
- `tables/compare_deploy_test.csv` — side-by-side deployment metrics



## Shared infrastructure

`evaluate_finetuned.py` delegates entirely to `mof_scaleup.score.run_evaluation`
(defined in `src/mof_scaleup/score/evaluate.py`).  `run_baselines.py` imports
`AsyncEvalRunner`, `ScoringPipeline`, and JSONL helpers from `mof_scaleup.score`.

`run_classical_baselines.py`, `run_dl_baselines.py`, and
`run_oss_llm_baselines.py` are self-contained and depend only on
standard scientific Python packages.
