"""Step 4 — Label Construction.

Label definitions (P_s / P_a / U / N), payload building for the
classification model, and field-level text helpers.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any, Dict, List, Optional

import pandas as pd

from .prompts import CLASSIFICATION_SYSTEM_PROMPT

# ---------------------------------------------------------------------------
# Label mapping
# ---------------------------------------------------------------------------
REPEAT_MAP = {"P_s": 1, "P_a": 1, "U": 1, "N": 0}


def mapped_train_label(label: str) -> Optional[str]:
    """Map original label to PU training label (N is excluded)."""
    if label in ("P_s", "P_a"):
        return "P"
    if label == "U":
        return "U"
    return None


def mapped_eval_label(label: str) -> Optional[str]:
    """Map original label to PU evaluation label."""
    if label in ("P_s", "P_a"):
        return "P"
    if label in ("U", "N"):
        return "U"
    return None


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------
def clean_text(x: Any) -> Optional[str]:
    if pd.isna(x):
        return None
    s = str(x).strip()
    if s == "":
        return None
    s = re.sub(r"\s+", " ", s)
    return s


def clean_label(x: Any) -> Optional[str]:
    if pd.isna(x):
        return None
    s = str(x).strip()
    s = s.replace("Ps", "P_s").replace("Pa", "P_a")
    return s


def safe_group_id(row: pd.Series) -> str:
    file_id = clean_text(row.get("file_id"))
    if file_id:
        return file_id
    doi = clean_text(row.get("article_doi"))
    if doi:
        return f"doi::{doi}"
    return f"row::{clean_text(row.get('Reaction_id'))}"


def _choose_preferred(primary: Any, fallback: Any) -> Optional[str]:
    a = clean_text(primary)
    if a:
        return a
    return clean_text(fallback)


def choose_metal(row: pd.Series) -> Optional[str]:
    return _choose_preferred(row.get("metal"), row.get("metal_abbr"))


def choose_linker(row: pd.Series, drop_if_missing: bool = False) -> Optional[str]:
    v = _choose_preferred(row.get("linker"), row.get("linker_abbr"))
    if v is not None:
        return v
    return None if drop_if_missing else "unknown"


def _choose_modulator(row: pd.Series) -> str:
    return _choose_preferred(row.get("modulator"), row.get("modulator_abbr")) or "none"


def _join_solvents(row: pd.Series) -> str:
    solvents: List[str] = []
    for col in ["solvent_1_name", "solvent_2_name", "solvent_3_name"]:
        s = clean_text(row.get(col))
        if s and s not in solvents:
            solvents.append(s)
    return " and ".join(solvents) if solvents else "unknown"


def _fmt_num(x: Any, unit: str, digits: int = 3) -> str:
    if pd.isna(x):
        return "unknown"
    try:
        v = float(x)
        if math.isnan(v):
            return "unknown"
        txt = f"{v:.{digits}f}".rstrip("0").rstrip(".")
        return f"{txt} {unit}".strip()
    except Exception:
        s = clean_text(x)
        return s if s else "unknown"


def _fmt_yield(x: Any) -> str:
    if pd.isna(x):
        return "unknown"
    try:
        v = float(x)
        if math.isnan(v):
            return "unknown"
        txt = f"{v:.3f}".rstrip("0").rstrip(".")
        return f"{txt} %"
    except Exception:
        s = clean_text(x)
        return s if s else "unknown"


# ---------------------------------------------------------------------------
# Payload construction
# ---------------------------------------------------------------------------
def build_user_payload(row: pd.Series) -> Dict[str, str]:
    """Build the JSON payload sent to the classification model."""
    return {
        "metal": choose_metal(row) or "unknown",
        "linker": choose_linker(row) or "unknown",
        "modulator": _choose_modulator(row),
        "metal_linker_ratio": clean_text(row.get("metal_linker_ratio_text")) or "unknown",
        "solvent": _join_solvents(row),
        "temperature": _fmt_num(row.get("temperature_c"), "\u00b0C"),
        "time": _fmt_num(row.get("time_h"), "h"),
        "vessel": clean_text(row.get("vessel_type")) or "unknown",
        "stirring": clean_text(row.get("stirring")) or "unknown",
        "yield_percent": _fmt_yield(row.get("yield_percent")),
    }


def build_messages(
    payload: Dict[str, str],
    assistant_label: str,
    system_prompt: Optional[str] = None,
) -> List[Dict[str, str]]:
    """Build the [system, user, assistant] message list for JSONL.

    Parameters
    ----------
    system_prompt:
        Override the default classification system prompt.  When ``None``
        (the default), uses ``CLASSIFICATION_SYSTEM_PROMPT``.
    """
    return [
        {"role": "system", "content": system_prompt or CLASSIFICATION_SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        {"role": "assistant", "content": assistant_label},
    ]
