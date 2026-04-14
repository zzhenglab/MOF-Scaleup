"""Shared async batch runner for LLM evaluation experiments.

Provides:
- JSONL / message helpers used by all experiment scripts
- ``make_call_kwargs`` — model-specific chat.completions parameters
- ``AsyncEvalRunner`` — concurrent inference loop with progress reporting

Experiment scripts (``experiments/``) import from here so the scheduling
boilerplate lives in one place.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from pathlib import Path
from typing import Any, Callable, Coroutine, Dict, List, Optional, Tuple

import pandas as pd

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
MAX_CONCURRENCY = 40
RETRIES = 6
SEED = 7
TEMPERATURE = 0
TOP_P = 1
MAX_TOKENS = 2
TOP_LOGPROBS = 5


# ---------------------------------------------------------------------------
# JSONL / message helpers
# ---------------------------------------------------------------------------
def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    """Load a JSONL file into a list of dicts."""
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def get_msg(record: Dict[str, Any], role: str) -> str:
    """Return the content of the first message with *role* in *record*."""
    for m in record.get("messages", []):
        if m.get("role") == role:
            return m.get("content", "")
    return ""


def build_messages(record: Dict[str, Any]) -> List[Dict[str, str]]:
    """Extract system + user messages from a JSONL record."""
    return [
        {"role": "system", "content": get_msg(record, "system")},
        {"role": "user", "content": get_msg(record, "user")},
    ]


def gold_label(record: Dict[str, Any]) -> str:
    """Return 'P' or 'U' from the assistant message, or '' if absent."""
    g = get_msg(record, "assistant").strip().upper()
    return g if g in ("P", "U") else ""


def shorten(s: str, n: int = 180) -> str:
    """Collapse whitespace and truncate to *n* characters."""
    s = re.sub(r"\s+", " ", s)
    return s[:n] + ("..." if len(s) > n else "")


def fmt_time(seconds: float) -> str:
    """Format seconds as MM:SS."""
    m, s = divmod(int(seconds), 60)
    return f"{m:02d}:{s:02d}"


def norm_model_path(name: str) -> str:
    """Sanitize a model name for use as a filesystem path component."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


# ---------------------------------------------------------------------------
# Model-specific call kwargs
# ---------------------------------------------------------------------------
def make_call_kwargs(
    model_name: str, messages: List[Dict[str, str]]
) -> Dict[str, Any]:
    """Build chat.completions.create kwargs for P/U binary classification.

    Handles two families:

    * ``gpt-5.1`` reasoning model — disable reasoning for speed, use
      ``reasoning_effort="none"`` and a larger token budget.  Logprobs are
      available and requested so downstream ``prob_P`` extraction works.
    * ``gpt-4.x`` and fine-tuned variants — standard temperature=0 with
      logprobs so token-level probabilities can be extracted.

    Other ``gpt-5.x`` variants (e.g. ``gpt-5``, ``gpt-5.2``) are *not*
    supported because their logprobs availability is unknown and omitting them
    causes ``ScoringPipeline.fit()`` to fail on missing ``prob_P`` values.
    Pass a ``gpt-5.1`` or ``gpt-4.x`` model name instead.

    Raises
    ------
    ValueError
        If the model name matches ``gpt-5`` but is not ``gpt-5.1``.
    """
    name = model_name.lower()
    base: Dict[str, Any] = {"model": model_name, "messages": messages, "seed": SEED}
    if name.startswith("gpt-5.1"):
        base.update({
            "reasoning_effort": "none",
            "temperature": TEMPERATURE, "top_p": TOP_P,
            "max_completion_tokens": 64,
            "logprobs": True, "top_logprobs": TOP_LOGPROBS,
        })
    elif re.match(r"gpt-5", name):
        raise ValueError(
            f"Model '{model_name}' is not supported by make_call_kwargs. "
            "Only 'gpt-5.1' is supported in the gpt-5 family because other "
            "variants do not reliably expose logprobs, which are required for "
            "prob_P extraction in ScoringPipeline. Use gpt-5.1 or a gpt-4.x model."
        )
    else:
        base.update({
            "temperature": TEMPERATURE, "top_p": TOP_P,
            "max_completion_tokens": MAX_TOKENS,
            "logprobs": True, "top_logprobs": TOP_LOGPROBS,
        })
    return base


# ---------------------------------------------------------------------------
# Async batch runner
# ---------------------------------------------------------------------------
class AsyncEvalRunner:
    """Manages concurrent LLM inference over a batch of evaluation records.

    Provides a generic async loop (semaphore + ``as_completed``) so that
    experiment scripts only need to define *what* to call per record, not
    *how* to schedule it.

    Usage::

        runner = AsyncEvalRunner(max_concurrency=40, retries=6)

        async def build_row(aclient, rec):
            messages = build_messages(rec)
            text, choice = await runner.call(aclient, MODEL_ID, messages)
            return {"id": rec["example_id"], "pred": text, ...}

        async def main():
            aclient = AsyncOpenAI()
            records = load_jsonl(Path("val_gold_pn.jsonl"))
            df = await runner.run_batch(aclient, records, build_row, Path("out.csv"))

        asyncio.run(main())
    """

    def __init__(
        self,
        max_concurrency: int = MAX_CONCURRENCY,
        retries: int = RETRIES,
        progress_every: int = 10,
    ) -> None:
        self.max_concurrency = max_concurrency
        self.retries = retries
        self.progress_every = progress_every

    # ------------------------------------------------------------------
    async def call(
        self,
        aclient: Any,
        model_name: str,
        messages: List[Dict[str, str]],
        *,
        extra_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, Any]:
        """Single classification call with exponential-backoff retry.

        Returns ``(text, choice)`` where *choice* is ``None`` on final failure.
        Callers should treat ``choice is None`` as an API failure.
        """
        kwargs = make_call_kwargs(model_name, messages)
        if extra_kwargs:
            kwargs.update(extra_kwargs)

        for attempt in range(self.retries):
            try:
                resp = await aclient.chat.completions.create(**kwargs)
                ch = resp.choices[0]
                return (ch.message.content or "").strip(), ch
            except Exception as e:
                if attempt == self.retries - 1:
                    print(f"[Runner] Final failure after {self.retries} attempts: {repr(e)}")
                    return "", None
                await asyncio.sleep(min(60, 2 ** attempt))
        return "", None  # unreachable

    # ------------------------------------------------------------------
    async def run_batch(
        self,
        aclient: Any,
        records: List[Dict[str, Any]],
        build_row_fn: Callable[..., Coroutine[Any, Any, Dict[str, Any]]],
        csv_out: Path,
        *,
        label: str = "",
    ) -> pd.DataFrame:
        """Run *build_row_fn* concurrently over all records, save CSV, return df.

        Parameters
        ----------
        aclient:
            An ``AsyncOpenAI`` client instance.
        records:
            List of JSONL records to process.
        build_row_fn:
            Async callable ``(aclient, rec) -> dict`` that performs the model
            call and returns one result row.
        csv_out:
            Output path for the result CSV.
        label:
            Optional tag included in progress lines (e.g., ``"val_gold"``).
        """
        if not records:
            tag = f": {label}" if label else ""
            print(f"[Runner] Skipping empty batch{tag}")
            return pd.DataFrame()

        tag = f"[{label}] " if label else ""
        print(f"\n{tag}Running {len(records)} records...")

        sem = asyncio.Semaphore(self.max_concurrency)
        started = time.time()
        done_rows: List[Dict[str, Any]] = []
        n = len(records)

        async def _worker(rec: Dict[str, Any]) -> Dict[str, Any]:
            async with sem:
                return await build_row_fn(aclient, rec)

        tasks = [asyncio.create_task(_worker(rec)) for rec in records]
        processed = 0
        for coro in asyncio.as_completed(tasks):
            row = await coro
            done_rows.append(row)
            processed += 1
            if processed % self.progress_every == 0 or processed == n:
                elapsed = time.time() - started
                eta = elapsed / processed * (n - processed)
                print(
                    f"{tag}[{processed}/{n}] "
                    f"elapsed {fmt_time(elapsed)} eta {fmt_time(eta)}"
                )

        df = pd.DataFrame(done_rows)
        csv_out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(csv_out, index=False, encoding="utf-8-sig")
        print(f"{tag}Saved: {csv_out}")
        return df
