"""Scoring — Step 7 of the workflow.

7. **Calibrated Scoring** (`pipeline`): ``ScoringPipeline`` applies PU
   correction, Platt scaling, and threshold selection.

Also provides ``AsyncEvalRunner`` for concurrent LLM inference and all
metric / logprob-extraction utilities, plus ``run_evaluation`` which
orchestrates the full inference + calibration + metrics pipeline used
during finetune iteration (called by ``mof-scaleup score``).
"""

from .evaluate import DEFAULT_MODEL_ID, run_evaluation
from .metrics import (
    extract_logprobs_debug,
    gold_metrics,
    parse_pred_label,
    summarize_file_level,
)
from .pipeline import ScoringPipeline
from .runner import (
    AsyncEvalRunner,
    build_messages,
    get_msg,
    gold_label,
    load_jsonl,
    make_call_kwargs,
    norm_model_path,
    shorten,
)

__all__ = [
    # evaluate
    "DEFAULT_MODEL_ID",
    "run_evaluation",
    # pipeline
    "ScoringPipeline",
    # metrics
    "extract_logprobs_debug",
    "gold_metrics",
    "parse_pred_label",
    "summarize_file_level",
    # runner
    "AsyncEvalRunner",
    "build_messages",
    "get_msg",
    "gold_label",
    "load_jsonl",
    "make_call_kwargs",
    "norm_model_path",
    "shorten",
]
