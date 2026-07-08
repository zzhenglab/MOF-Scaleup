# Git Commit Checklist for R1-M5

Run these commands from inside Resub-MOFScale/ before submitting the revision.

## Step 1: Stage the updated code and data files

```bash
# Core fix (R1-M2): N split logic change
git add src/mof_scaleup/curate/split.py

# Updated JSONL splits (result of mof-scaleup prepare with the fixed split)
git add out/train_pu.jsonl
git add out/val_gold_pn.jsonl out/test_gold_pn.jsonl
git add out/val_deploy_pu.jsonl out/test_deploy_pu.jsonl
git add out/prepared_protocols_with_split.xlsx

# New baseline evaluation scripts (R1-M6)
git add eval/run_embedding_baselines.py
git add eval/run_revised_baselines.py

# Planner-generated resources (R1-M5) — verify they are already tracked:
git add src/mof_scaleup/data/pdf_config.json
git add src/mof_scaleup/data/solvent_aliases.json
git add src/mof_scaleup/prompts/extraction_v1.json
git add src/mof_scaleup/prompts/classification_v1.json

# Reproducibility documentation (new)
git add docs/reproducibility/MODEL_ROLES.md
git add docs/reproducibility/source_dois.csv
```

## Step 2: Commit

```bash
git commit -m "revision: R1-M5 reproducibility + R1-M2 N-split fix + R1-M6 embedding baselines

- Added MODEL_ROLES.md documenting which LLM is used at each stage
  (GPT-5.4 for extraction, GPT-4.1 for fine-tuning).
- Confirmed planner-generated resources (pdf_config.json,
  solvent_aliases.json, prompts/*.json) are tracked in the repo.
- Generated source DOI list (docs/reproducibility/source_dois.csv).
- Fixed N-example split in curate/split.py (R1-M2): N is now split
  independently 50/50 into val/test gold; 0 N discarded (was 114).
- Updated JSONL splits accordingly; all downstream results recomputed.
- Added embedding ML baselines (R1-M6): eval/run_embedding_baselines.py."
```

## Step 3: Push to the revision branch and open a PR

```bash
git push origin revision/r1m2-n-split
# Then open a Pull Request on GitHub titled:
# [Revision] R1-M5 reproducibility + R1-M2 N-split + R1-M6 embedding baselines
```

## What downstream users need to reproduce results

They only need:
1. `pip install -e .`
2. `synthesis_protocols_dataset.xlsx`  (already in repo)
3. Their own `OPENAI_API_KEY` (to run fine-tuning or inference)
4. `mof-scaleup prepare --data-path synthesis_protocols_dataset.xlsx`
5. `mof-scaleup finetune` or use the released model ID directly.

They do NOT need to re-run Stage 1 (PDF extraction).
