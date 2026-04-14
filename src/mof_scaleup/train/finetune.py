"""Step 6 — PU Fine-Tuning.

Uploads the training JSONL to the OpenAI Files API, creates a fine-tuning
job, and polls until completion.  Exposed via ``mof-scaleup finetune``.
"""

from __future__ import annotations

import time
from pathlib import Path

from openai import OpenAI

POLL_INTERVAL = 30
DEFAULT_BASE_MODEL = "gpt-4.1"


def run_finetune(
    train_file: str = "out/train_pu.jsonl",
    base_model: str = DEFAULT_BASE_MODEL,
    suffix: str = "scale-up-score",
    poll: bool = True,
) -> str:
    """Upload *train_file*, create a fine-tuning job, and return the job ID.

    If *poll* is True, blocks until the job reaches a terminal state and
    prints the resulting fine-tuned model ID.
    """
    client = OpenAI()
    path = Path(train_file)
    if not path.exists():
        raise FileNotFoundError(f"Training file not found: {path}")

    print(f"Uploading {path} ...")
    with path.open("rb") as f:
        file_obj = client.files.create(file=f, purpose="fine-tune")
    print(f"  file_id = {file_obj.id}")

    print(f"Creating fine-tuning job  (base={base_model}, suffix={suffix}) ...")
    job = client.fine_tuning.jobs.create(
        training_file=file_obj.id,
        model=base_model,
        suffix=suffix,
    )
    print(f"  job_id  = {job.id}")

    if poll:
        poll_job(job.id)

    return job.id


def poll_job(job_id: str) -> str:
    """Poll *job_id* until terminal; print and return the fine-tuned model ID."""
    client = OpenAI()
    terminal = {"succeeded", "failed", "cancelled"}

    while True:
        job = client.fine_tuning.jobs.retrieve(job_id)
        tokens = getattr(job, "trained_tokens", None)
        print(f"[{job_id}]  status={job.status}" + (f"  trained_tokens={tokens}" if tokens else ""))
        if job.status in terminal:
            break
        time.sleep(POLL_INTERVAL)

    if job.status != "succeeded":
        raise RuntimeError(f"Fine-tuning job {job_id} ended with status: {job.status}")

    model_id: str = job.fine_tuned_model
    print(f"\nFine-tuned model: {model_id}")
    print(f"Next step — evaluate:\n  mof-scaleup score --model-id {model_id}")
    return model_id
