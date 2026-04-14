"""Ground Truth Defining — Steps 4–5 of the ESU-MOF workflow.

4. **Label Construction** (`label`): P_s / P_a / U / N label definitions,
   payload building for the classification model.
5. **Paper-Level Splitting** (`split`): stratified group split and JSONL
   generation for training and evaluation.
"""

from .label import build_user_payload
from .split import prepare_dataset

__all__ = [
    "build_user_payload", 
    "prepare_dataset"
    ]
