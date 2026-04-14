"""Fine-Tuning — Step 6 of the ESU-MOF workflow.

6. **PU Fine-Tuning** (`finetune`): uploads the training JSONL to the OpenAI
   Files API, creates a fine-tuning job on ``gpt-4.1``, and polls until the
   fine-tuned model ID is available.
"""

from .finetune import poll_job, run_finetune

__all__ = ["run_finetune", "poll_job"]
