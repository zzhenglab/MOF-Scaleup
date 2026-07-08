# Model Roles in the ScaleMOF Pipeline

This document clarifies which LLM is used at each stage of the pipeline,
addressing Reviewer 1 Major Comment 5 (R1-M5).

## Stage 1 — PDF Extraction (`mof-scaleup extract`)

| Component | Model | Purpose |
|---|---|---|
| ExtractionAgent | **GPT-5.4** (gpt-5.1-preview) | Extracts structured synthesis protocols from PDF text; outputs SynthesisRecord JSON objects. |
| PdfConfigPlanner | **GPT-5.4** | Generates focus keywords for PDF pre-selection (persisted in `data/pdf_config.json`). |
| SolventAliasPlanner | **GPT-5.4** | Builds solvent canonicalisation table (persisted in `data/solvent_aliases.json`). |

**Key point**: Stage 1 is *upstream preprocessing only*. Its output
(`synthesis_protocols_dataset.xlsx`) is released directly in this repository.
**Downstream users can skip Stage 1 entirely** and start from the Excel file.

## Stage 2 — Dataset Preparation (`mof-scaleup prepare`)

No LLM is called. Pure Python (pandas, scikit-learn) splits the dataset
into JSONL files for training and evaluation.

## Stage 3 — Fine-Tuning (`mof-scaleup finetune`)

| Component | Model | Purpose |
|---|---|---|
| Fine-tuning base | **GPT-4.1** | Base model uploaded to OpenAI fine-tuning API. Trained on `train_pu.jsonl` to classify protocols as P (scale-up candidate) or U (unlabeled). |
| Resulting model | `ft:gpt-4.1-2025-04-14:deep-synthesis-lab:scale-up-score:DR7MY0RW` | The fine-tuned ScaleMOF model used for all evaluation. |

## Stage 4 — Scoring and Evaluation (`mof-scaleup score`)

| Component | Model | Purpose |
|---|---|---|
| Inference | **ScaleMOF** (fine-tuned GPT-4.1) | Scores each protocol; outputs logprob of token "P". |
| Calibration | ScoringPipeline | PU correction (ĉ = 0.841) + Platt scaling + threshold selection on val_gold. No LLM call. |

## Zero-shot Baselines

GPT-4.1 and GPT-5.1 in **zero-shot mode** (no fine-tuning) use the
identical system + user prompt as ScaleMOF. The performance gap between
zero-shot GPT-4.1 (69% BA) and fine-tuned ScaleMOF (93.5% BA) isolates
the contribution of task-specific fine-tuning.

## Summary

```
PDF literature
    └─ GPT-5.4 extraction ──────► synthesis_protocols_dataset.xlsx
                                         │
                                   (Stage 2: prepare)
                                         │
                             ┌───────────┴───────────┐
                             ▼                       ▼
                   GPT-4.1 fine-tuning          Evaluation splits
                   (ScaleMOF model)              (JSONL files)
                             │                       │
                             └───────────────────────┘
                                         │
                                   (Stage 4: score)
                                         ▼
                                  Calibrated metrics
```
