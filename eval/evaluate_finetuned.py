"""Bench entry point for the fine-tuned GPT-4.1 model on the ScaleMOF dataset.

Runs inference on all four eval splits, applies the ScoringPipeline
(PU correction + Platt scaling + threshold selection on val_gold), and
writes scored CSVs, metrics tables, and bootstrap CIs.

The core logic lives in ``mof_scaleup.score`` and is shared with the
``mof-scaleup score`` CLI command.  Use this script to reproduce paper
results or compare a checkpoint against baselines after exporting
predictions:

    # Run inference + calibration (produces scored CSVs and metrics tables)
    python eval/evaluate_finetuned.py \\
        --model-id ft:gpt-4.1-2025-04-14:deep-synthesis-lab:scale-up-score:DR7MY0RW

    # Then compare against baseline results (no API calls needed)
    python eval/run_baselines.py --data-dir out --models gpt-4.1 gpt-4.1-mini

See ``eval/README.md`` for the full benchmark results table.
"""

from __future__ import annotations

import argparse

from mof_scaleup.score import DEFAULT_MODEL_ID, run_evaluation


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--data-dir", default=None,
        help="Directory containing JSONL splits (default: <repo>/out)",
    )
    p.add_argument(
        "--model-id", default=DEFAULT_MODEL_ID,
        help="Fine-tuned model ID (ft:gpt-4.1-...)",
    )
    p.add_argument("--no-platt", action="store_true", help="Skip Platt scaling")
    p.add_argument(
        "--bootstrap-n", type=int, default=1000,
        help="Bootstrap resamples for CI",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_evaluation(
        data_dir=args.data_dir,
        model_id=args.model_id,
        use_platt=not args.no_platt,
        bootstrap_n=args.bootstrap_n,
    )
