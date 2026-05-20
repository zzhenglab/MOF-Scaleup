"""End-to-end evaluation of the fine-tuned GPT-4.1 model on the ScaleMOF dataset.

Called during finetune iteration via ``mof-scaleup score`` or the Python API::

    from mof_scaleup.score import run_evaluation
    run_evaluation(data_dir="out", model_id="ft:gpt-4.1-...:your-job-id")

Runs async inference on four JSONL splits, applies the ScoringPipeline
(PU correction + Platt scaling + threshold selection on val_gold), and
writes scored CSVs, metrics tables, and bootstrap CIs under timestamped
``out/eval_outputs_*/`` and ``out/eval_tables_*/`` directories.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
from openai import AsyncOpenAI

from .metrics import extract_logprobs_debug, parse_pred_label, summarize_file_level
from .pipeline import ScoringPipeline
from .runner import (
    AsyncEvalRunner,
    MAX_CONCURRENCY,
    RETRIES,
    build_messages,
    get_msg,
    gold_label,
    load_jsonl,
    shorten,
)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
_DEFAULT_DATA_DIR = _REPO_ROOT / "out"

DEFAULT_MODEL_ID = "ft:gpt-4.1-2025-04-14:deep-synthesis-lab:scale-up-score:DR7MY0RW"

_SPLITS = [
    ("val_gold",    "val_gold_pn.jsonl"),
    ("test_gold",   "test_gold_pn.jsonl"),
    ("val_deploy",  "val_deploy_pu.jsonl"),
    ("test_deploy", "test_deploy_pu.jsonl"),
]

_runner = AsyncEvalRunner(max_concurrency=MAX_CONCURRENCY, retries=RETRIES)


# ---------------------------------------------------------------------------
# Per-record row builder
# ---------------------------------------------------------------------------
async def _build_row(
    aclient: Any, rec: Dict[str, Any], model_id: str
) -> Dict[str, Any]:
    messages = build_messages(rec)
    text, choice = await _runner.call(aclient, model_id, messages)
    pred = parse_pred_label(text)

    if choice is not None and pred in ("P", "U"):
        debug = extract_logprobs_debug(choice, pred)
    else:
        debug = {
            "target_found": False, "target_token_index": None,
            "target_token_raw": None, "target_token_norm": None,
            "target_token_logprob": None, "matched_lp_P": None,
            "matched_lp_U": None, "prob_P": None, "prob_U": None,
            "chosen_is_argmax": None, "warning_pred_vs_prob": None,
            "all_output_tokens": [], "target_top_logprobs_raw": [],
        }

    return {
        "example_id":              str(rec.get("example_id", "")),
        "file_id":                 rec.get("file_id", ""),
        "group_id":                rec.get("group_id", ""),
        "split":                   rec.get("split", ""),
        "benchmark":               rec.get("benchmark", ""),
        "original_label":          rec.get("original_label", ""),
        "gold_mapped_label":       gold_label(rec),
        "user_text_short":         shorten(get_msg(rec, "user"), 240),
        "model_output":            text,
        "pred_label":              pred,
        "error":                   "" if choice else "api_failure",
        "prob_P":                  debug.get("prob_P"),
        "prob_U":                  debug.get("prob_U"),
        "matched_lp_P":            debug.get("matched_lp_P"),
        "matched_lp_U":            debug.get("matched_lp_U"),
        "target_found":            debug.get("target_found"),
        "target_token_index":      debug.get("target_token_index"),
        "target_token_raw":        debug.get("target_token_raw"),
        "target_token_norm":       debug.get("target_token_norm"),
        "target_token_logprob":    debug.get("target_token_logprob"),
        "chosen_is_argmax":        debug.get("chosen_is_argmax"),
        "warning_pred_vs_prob":    debug.get("warning_pred_vs_prob"),
        "all_output_tokens_json":  json.dumps(
            debug.get("all_output_tokens", []), ensure_ascii=False
        ),
        "target_top_logprobs_raw_json": json.dumps(
            debug.get("target_top_logprobs_raw", []), ensure_ascii=False
        ),
    }


# ---------------------------------------------------------------------------
# Inference loop
# ---------------------------------------------------------------------------
async def _run_inference(
    aclient: Any, model_id: str, base: Path, eval_dir: Path
) -> Dict[str, pd.DataFrame]:
    """Run model inference on all four eval splits and save raw CSVs."""
    frames: Dict[str, pd.DataFrame] = {}
    for split_name, filename in _SPLITS:
        records = load_jsonl(base / filename)
        csv_out = eval_dir / f"{split_name}_eval.csv"
        df = await _runner.run_batch(
            aclient,
            records,
            lambda ac, rec, mid=model_id: _build_row(ac, rec, mid),
            csv_out,
            label=split_name,
        )
        frames[split_name] = df
    return frames


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def run_evaluation(
    data_dir: Optional[str] = None,
    model_id: str = DEFAULT_MODEL_ID,
    use_platt: bool = True,
    bootstrap_n: int = 1000,
) -> Path:
    """Run the full evaluation pipeline and return the output directory.

    Steps
    -----
    1. Async inference on all four JSONL splits.
    2. Fit ``ScoringPipeline`` on ``val_gold`` (PU correction + Platt).
    3. Score all splits; save ``*_scored.csv``.
    4. Gold metrics table (balanced accuracy, F1, MCC, ROC-AUC).
    5. Bootstrap 95 % CI on ``test_gold``.
    6. Deployment metrics table (ROC-AUC, AP, Precision@k).
    7. File-level deployment metrics and summaries.

    Args:
        data_dir:    Directory containing JSONL splits (default: ``<repo>/out``).
        model_id:    Fine-tuned model ID (``ft:gpt-4.1-...``).
        use_platt:   Whether to apply Platt scaling.
        bootstrap_n: Bootstrap resamples for CI.

    Returns:
        Path to the timestamped ``eval_outputs_*`` directory.
    """
    aclient = AsyncOpenAI()
    base = Path(data_dir) if data_dir else _DEFAULT_DATA_DIR
    run_tag = pd.Timestamp.utcnow().strftime("%Y%m%d_%H%M%S")
    eval_dir  = base / f"eval_outputs_{run_tag}"
    table_dir = base / f"eval_tables_{run_tag}"
    eval_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    # 1. inference
    frames = asyncio.run(_run_inference(aclient, model_id, base, eval_dir))

    # 2. fit calibration pipeline on val_gold
    pipe = ScoringPipeline(use_platt=use_platt, bootstrap_n=bootstrap_n)
    pipe.fit(frames["val_gold"])
    print(f"\nc_hat = {pipe.c_hat:.6f}  threshold = {pipe.threshold:.4f}")

    # 3. score all splits
    for split_name in frames:
        frames[split_name] = pipe.transform(frames[split_name])
        frames[split_name].to_csv(
            eval_dir / f"{split_name}_scored.csv", index=False, encoding="utf-8-sig"
        )

    # 4. gold metrics table
    gold_rows = [
        {"set": name, **pipe.gold_metrics(frames[name])}
        for name in ("val_gold", "test_gold")
    ]
    gold_table = pd.DataFrame(gold_rows)
    gold_table.to_csv(
        table_dir / "gold_metrics_table.csv", index=False, encoding="utf-8-sig"
    )
    print("\n=== Gold benchmark ===")
    print(gold_table.to_string(index=False))

    # 5. bootstrap CI on test_gold
    ci_table = pipe.bootstrap_ci(frames["test_gold"])
    if len(ci_table) > 0:
        ci_table.to_csv(
            table_dir / "gold_test_bootstrap_ci.csv", index=False, encoding="utf-8-sig"
        )

    # 6. deployment metrics
    deploy_rows = [
        {"set": name, **pipe.deploy_metrics(frames[name])}
        for name in ("val_deploy", "test_deploy")
    ]
    deploy_table = pd.DataFrame(deploy_rows)
    deploy_table.to_csv(
        table_dir / "deploy_metrics_table.csv", index=False, encoding="utf-8-sig"
    )
    print("\n=== Deployment benchmark ===")
    print(deploy_table.to_string(index=False))

    # 7. file-level deployment
    for split_name in ("val_deploy", "test_deploy"):
        file_df = pipe.deploy_file_metrics(frames[split_name])
        file_df.to_csv(
            table_dir / f"{split_name}_file_metrics.csv", index=False, encoding="utf-8-sig"
        )
        summary = summarize_file_level(file_df, split_name)
        summary.to_csv(
            table_dir / f"{split_name}_file_summary.csv", index=False, encoding="utf-8-sig"
        )

    # metadata
    meta = {
        "run_tag": run_tag, "model_id": model_id,
        "c_hat": pipe.c_hat, "threshold": pipe.threshold,
    }
    (table_dir / "run_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    print(f"\nOutputs: {eval_dir}")
    return eval_dir
