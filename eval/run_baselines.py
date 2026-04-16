"""Zero-shot API LLM baselines for comparison against the fine-tuned model.

Evaluates zero-shot models via OpenAI-compatible APIs on the same eval splits.
Applies ScoringPipeline per model (PU correction + Platt scaling + threshold
selection on val_gold), and writes per-model CSVs and comparison tables.

Models covered (all zero-shot, no fine-tuning):
  · GPT-4.1  / GPT-5.1      — OpenAI API      (OPENAI_API_KEY)
  · deepseek-chat (V3.2)    — DeepSeek API    (DEEPSEEK_API_KEY)

Usage (from anywhere — paths are resolved relative to this file)::

    # OpenAI models
    python eval/run_baselines.py --models gpt-4.1 gpt-5.1

    # DeepSeek via api.deepseek.com  (set DEEPSEEK_API_KEY first)
    python eval/run_baselines.py --models deepseek-chat \\
        --deepseek-api-key $DEEPSEEK_API_KEY

    # All three at once
    python eval/run_baselines.py \\
        --models gpt-4.1 gpt-5.1 deepseek-chat --deepseek-api-key $DEEPSEEK_API_KEY
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from openai import AsyncOpenAI

from mof_scaleup.score import (
    AsyncEvalRunner,
    ScoringPipeline,
    build_messages,
    extract_logprobs_debug,
    gold_label,
    load_jsonl,
    norm_model_path,
    parse_pred_label,
    summarize_file_level,
)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_DATA_DIR = _REPO_ROOT / "out"

DEFAULT_BASELINE_MODELS = {
    "gpt-4.1": "gpt-4.1", "gpt-5.1": "gpt-5.1", "deepseek-chat": "deepseek-chat",
}
MAX_CONCURRENCY = 40
RETRIES = 6

DEEPSEEK_API_BASE = "https://api.deepseek.com/v1"

_runner = AsyncEvalRunner(
    max_concurrency=MAX_CONCURRENCY, retries=RETRIES, progress_every=20)


def _is_deepseek(model_name: str) -> bool:
    return model_name.lower().startswith("deepseek")

_SPLITS = [
    ("val_gold", "val_gold_pn.jsonl"),
    ("test_gold", "test_gold_pn.jsonl"),
    ("val_deploy", "val_deploy_pu.jsonl"),
    ("test_deploy", "test_deploy_pu.jsonl"),
]


# ---------------------------------------------------------------------------
# Per-record row builder
# ---------------------------------------------------------------------------
async def _build_row(
    aclient: Any, rec: Dict[str, Any], model_name: str
) -> Dict[str, Any]:
    messages = build_messages(rec)
    text, choice = await _runner.call(aclient, model_name, messages)
    pred = parse_pred_label(text)

    if choice is not None and pred in ("P", "U"):
        debug = extract_logprobs_debug(choice, pred)
    else:
        debug = {
            "target_found": False, "prob_P": None, "prob_U": None,
            "matched_lp_P": None, "matched_lp_U": None,
            "all_output_tokens": [], "target_top_logprobs_raw": [],
        }

    return {
        "example_id": str(rec.get("example_id", "")),
        "file_id": rec.get("file_id", ""),
        "group_id": rec.get("group_id", ""),
        "original_label": rec.get("original_label", ""),
        "gold_mapped_label": gold_label(rec),
        "model_output": text,
        "pred_label": pred,
        "prob_P": debug.get("prob_P"),
        "prob_U": debug.get("prob_U"),
        "matched_lp_P": debug.get("matched_lp_P"),
        "matched_lp_U": debug.get("matched_lp_U"),
        "target_found": debug.get("target_found"),
    }


# ---------------------------------------------------------------------------
# Baseline pipeline
# ---------------------------------------------------------------------------
async def _run_model_inference(
    aclient: Any,
    model_name: str,
    base: Path,
    model_dir: Path,
) -> Dict[str, pd.DataFrame]:
    """Run inference for one model over all four eval splits."""
    frames: Dict[str, pd.DataFrame] = {}
    for split_name, filename in _SPLITS:
        records = load_jsonl(base / filename)
        csv_out = model_dir / f"{split_name}_eval.csv"
        df = await _runner.run_batch(
            aclient,
            records,
            lambda ac, rec, mn=model_name: _build_row(ac, rec, mn),
            csv_out,
            label=f"{model_name}/{split_name}",
        )
        frames[split_name] = df
    return frames


def run_baselines(
    data_dir: Optional[str] = None,
    baseline_models: Optional[Dict[str, str]] = None,
    use_platt: bool = True,
    bootstrap_n: int = 1000,
    deepseek_api_key: Optional[str] = None,
    deepseek_api_base: str = DEEPSEEK_API_BASE,
) -> Path:
    """Run zero-shot API baseline evaluation and return the output directory.

    Args:
        data_dir:          directory containing JSONL splits
                           (default: ``<repo_root>/out``).
        baseline_models:   dict mapping display label → API model name.
        use_platt:         whether to apply Platt scaling.
        bootstrap_n:       bootstrap resamples for CI.
        deepseek_api_key:  API key for DeepSeek models; reads DEEPSEEK_API_KEY
                           env var if not provided.
        deepseek_api_base: base URL for DeepSeek API (default: api.deepseek.com/v1).
    """
    import os
    _ds_key = deepseek_api_key or os.environ.get("DEEPSEEK_API_KEY", "")

    models = baseline_models or DEFAULT_BASELINE_MODELS
    base = Path(data_dir) if data_dir else _DEFAULT_DATA_DIR
    run_tag = pd.Timestamp.utcnow().strftime("%Y%m%d_%H%M%S")
    root = base / f"baseline_compare_{run_tag}"
    eval_dir = root / "eval_outputs"
    table_dir = root / "tables"
    eval_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    # Validate DeepSeek key upfront before entering the event loop.
    for model_name in models.values():
        if _is_deepseek(model_name) and not _ds_key:
            raise ValueError(
                f"Model '{model_name}' requires a DeepSeek API key. "
                "Pass --deepseek-api-key or set DEEPSEEK_API_KEY."
            )

    async def _run_all() -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Run inference for every model inside a single event loop.

        Clients are created and closed here so their httpx connection pools
        are always torn down while the loop is still running — avoiding the
        ``RuntimeError: Event loop is closed`` that occurs on Windows when a
        client outlives the ``asyncio.run()`` that created it.
        """
        gold_rows: List[Dict[str, Any]] = []
        deploy_rows: List[Dict[str, Any]] = []

        for model_label, model_name in models.items():
            model_dir = eval_dir / norm_model_path(model_label)
            model_dir.mkdir(parents=True, exist_ok=True)

            # Build a client whose lifetime is scoped to this iteration.
            if _is_deepseek(model_name):
                aclient = AsyncOpenAI(api_key=_ds_key, base_url=deepseek_api_base)
            else:
                aclient = AsyncOpenAI()

            try:
                frames = await _run_model_inference(aclient, model_name, base, model_dir)
            finally:
                await aclient.close()

            # -- ScoringPipeline fitted per model on its own val_gold --------
            pipe = ScoringPipeline(use_platt=use_platt, bootstrap_n=bootstrap_n)
            pipe.fit(frames["val_gold"])
            print(f"\n[{model_label}] c_hat = {pipe.c_hat:.6f}  threshold = {pipe.threshold:.4f}")

            # -- Score all splits --------------------------------------------
            for split_name in frames:
                frames[split_name] = pipe.transform(frames[split_name])
                frames[split_name].to_csv(
                    model_dir / f"{split_name}_scored.csv", index=False, encoding="utf-8-sig"
                )

            # -- File-level deployment metrics --------------------------------
            for split_name in ("val_deploy", "test_deploy"):
                file_df = pipe.deploy_file_metrics(frames[split_name])
                file_df.to_csv(
                    model_dir / f"{split_name}_file_metrics.csv", index=False, encoding="utf-8-sig"
                )
                summary = summarize_file_level(file_df, split_name)
                summary.to_csv(
                    model_dir / f"{split_name}_file_summary.csv", index=False, encoding="utf-8-sig"
                )

            gold_rows.append({"model": model_label, **pipe.gold_metrics(frames["test_gold"])})
            deploy_rows.append({"model": model_label, **pipe.deploy_metrics(frames["test_deploy"])})

        return gold_rows, deploy_rows

    gold_rows, deploy_rows = asyncio.run(_run_all())

    # -- Comparison tables ---------------------------------------------------
    pd.DataFrame(gold_rows).to_csv(
        table_dir / "compare_gold_test.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(deploy_rows).to_csv(
        table_dir / "compare_deploy_test.csv", index=False, encoding="utf-8-sig"
    )

    print(f"\nBaseline outputs: {root}")
    return root


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default=None,
                   help=f"Directory containing JSONL splits (default: {_DEFAULT_DATA_DIR})")
    p.add_argument(
        "--models", nargs="+", default=["gpt-4.1", "gpt-5.1"],
        help="Zero-shot model names to evaluate (e.g. gpt-4.1 gpt-5.1 deepseek-chat)",
    )
    p.add_argument("--no-platt", action="store_true", help="Skip Platt scaling")
    p.add_argument("--bootstrap-n", type=int, default=1000, help="Bootstrap resamples")
    p.add_argument(
        "--deepseek-api-key", default=None,
        help="API key for DeepSeek models (falls back to DEEPSEEK_API_KEY env var)",
    )
    p.add_argument(
        "--deepseek-api-base", default=DEEPSEEK_API_BASE,
        help=f"Base URL for DeepSeek API (default: {DEEPSEEK_API_BASE})",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_baselines(
        data_dir=args.data_dir,
        baseline_models={m: m for m in args.models},
        use_platt=not args.no_platt,
        bootstrap_n=args.bootstrap_n,
        deepseek_api_key=args.deepseek_api_key,
        deepseek_api_base=args.deepseek_api_base,
    )
