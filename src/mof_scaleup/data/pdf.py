"""Step 1 — Literature Retrieval.

PDF text extraction, keyword-focused smart truncation, and main/SI grouping.
"""

from __future__ import annotations

import json
import logging
import os
import re
import unicodedata
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

logger = logging.getLogger(__name__)

try:
    from pypdf import PdfReader
    from pypdf.errors import PdfReadWarning

    warnings.filterwarnings("ignore", category=PdfReadWarning)
except ImportError:
    PdfReader = None  # type: ignore[assignment,misc]

# ---------------------------------------------------------------------------
# Config (loaded once at import time from pdf_config.json)
# ---------------------------------------------------------------------------

# Minimum number of focus_keywords expected in pdf_config.json.
# If the file is absent or has fewer keywords the LLM builder is triggered.
MIN_FOCUS_KEYWORDS: int = 25


def _count_keywords(cfg_path: Path) -> int:
    """Return the length of focus_keywords in *cfg_path*, or 0 on any error."""
    if not cfg_path.exists():
        return 0
    try:
        raw: Dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8"))
        kws = raw.get("focus_keywords", [])
        return len(kws) if isinstance(kws, list) else 0
    except Exception:
        return 0


def _load_config() -> Dict[str, Any]:
    """Ensure pdf_config.json is present with enough focus_keywords, then load it.

    Logic
    -----
    1. Count focus_keywords in the JSON (0 if file is missing / unreadable).
    2. If count < MIN_FOCUS_KEYWORDS, invoke ``PdfConfigPlanner`` from
       ``planners`` to call GPT-5.4 and augment the file.
    3. Parse and return the config dict (comment keys stripped).
    """
    cfg_path = Path(__file__).parent / "pdf_config.json"
    n_existing = _count_keywords(cfg_path)

    if n_existing < MIN_FOCUS_KEYWORDS:
        logger.info(
            "pdf_config.json has %d focus_keywords (MIN_FOCUS_KEYWORDS=%d); "
            "invoking LLM builder…",
            n_existing, MIN_FOCUS_KEYWORDS,
        )
        try:
            from .planners import PdfConfigPlanner  # noqa: PLC0415
            PdfConfigPlanner(out_path=cfg_path, target=MIN_FOCUS_KEYWORDS + 20).build()
        except Exception as exc:  # network error, missing API key, etc.
            logger.warning(
                "LLM pdf_config builder failed (%s); "
                "proceeding with %d existing keywords.",
                exc, n_existing,
            )

    if not cfg_path.exists():
        logger.warning(
            "pdf_config.json not found; using built-in defaults."
        )
        return {
            "max_article_chars": 1_200_000,
            "max_si_chars": 1_200_000,
            "truncation": {
                "default_max_chars": 120_000,
                "window": 1_800,
                "merge_gap": 300,
                "max_spans": 140,
                "min_focused_chars_ratio": 3,
                "head_ratio": 3,
                "tail_ratio": 4,
            },
            "focus_keywords": [],
        }

    try:
        raw: Dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Could not parse pdf_config.json: %s; using built-in defaults.", exc)
        return {
            "max_article_chars": 1_200_000,
            "max_si_chars": 1_200_000,
            "truncation": {
                "default_max_chars": 120_000,
                "window": 1_800,
                "merge_gap": 300,
                "max_spans": 140,
                "min_focused_chars_ratio": 3,
                "head_ratio": 3,
                "tail_ratio": 4,
            },
            "focus_keywords": [],
        }

    return {k: v for k, v in raw.items() if not k.startswith("_")}


_CFG = _load_config()

MAX_ARTICLE_CHARS: int = _CFG["max_article_chars"]
MAX_SI_CHARS: int = _CFG["max_si_chars"]
KEYWORDS: List[str] = _CFG["focus_keywords"]

_TRUNC = _CFG["truncation"]


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------
def read_pdf_text(path: str) -> str:
    """Extract all text from a PDF file."""
    if PdfReader is None:
        raise ImportError("pypdf is required: pip install pypdf")
    if not path or not os.path.exists(path):
        return ""
    try:
        reader = PdfReader(path)
        chunks = []
        for p in reader.pages:
            try:
                chunks.append(p.extract_text() or "")
            except Exception:
                continue
        return "\n".join(chunks).strip()
    except Exception:
        return ""


def normalize_text(s: str) -> str:
    """Unicode-normalize and collapse whitespace."""
    s = unicodedata.normalize("NFC", s or "")
    s = s.replace("\x00", " ")
    s = re.sub(r"[\u200B-\u200F\u202A-\u202E\u2060\uFEFF]", "", s)
    s = re.sub(r"\r\n?|\u2028|\u2029|\u0085", "\n", s)
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def keyword_focused_truncate(
    text: str,
    max_chars: int = _TRUNC["default_max_chars"],
    window: int = _TRUNC["window"],
) -> str:
    """Truncate long text while preserving keyword-rich windows."""
    text = normalize_text(text)
    if len(text) <= max_chars:
        return text
    low = text.lower()
    max_spans: int = _TRUNC["max_spans"]
    merge_gap: int = _TRUNC["merge_gap"]
    spans: List[Tuple[int, int]] = []
    for kw in KEYWORDS:
        for m in re.finditer(re.escape(kw), low):
            start = max(0, m.start() - window)
            end = min(len(text), m.end() + window)
            spans.append((start, end))
            if len(spans) >= max_spans:
                break
        if len(spans) >= max_spans:
            break
    if not spans:
        return text[:max_chars]
    spans.sort()
    merged: List[Tuple[int, int]] = []
    cur_s, cur_e = spans[0]
    for s, e in spans[1:]:
        if s <= cur_e + merge_gap:
            cur_e = max(cur_e, e)
        else:
            merged.append((cur_s, cur_e))
            cur_s, cur_e = s, e
    merged.append((cur_s, cur_e))
    out: List[str] = []
    total = 0
    for s, e in merged:
        chunk = text[s:e]
        if total + len(chunk) > max_chars:
            remain = max_chars - total
            if remain > 1000:
                out.append(chunk[:remain])
            break
        out.append(chunk)
        total += len(chunk)
    focused = "\n\n---SNIP---\n\n".join(out).strip()
    min_focused = max_chars // _TRUNC["min_focused_chars_ratio"]
    if len(focused) < min(25_000, min_focused):
        head = text[: max_chars // _TRUNC["head_ratio"]]
        tail = text[-max_chars // _TRUNC["tail_ratio"] :]
        focused = (
            head + "\n\n---SNIP---\n\n" + focused + "\n\n---SNIP---\n\n" + tail
        )[:max_chars]
    return focused[:max_chars]


# ---------------------------------------------------------------------------
# PDF grouping
# ---------------------------------------------------------------------------
def _is_si_filename(path: Path) -> bool:
    name = path.stem.lower()
    si_patterns = [
        r"(^|[_\-\s])(si|supp|suppl|supplement|supplementary)([_\-\s]|$)",
        r"supporting[_\-\s]?information",
        r"supporting[_\-\s]?info",
    ]
    return any(re.search(p, name) for p in si_patterns)


def sanitize_for_path(name: str) -> str:
    """Sanitize a string for use as a filesystem path component."""
    if not name:
        return "unknown"
    s = name.strip().replace("/", "_").replace("\\", "_").replace(":", "_")
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_.")
    return s[:180] or "item"


def group_pdfs(pdf_dir: str) -> List[Dict[str, str]]:
    """Group main-text and SI PDFs by DOI-derived key."""
    pdf_paths = sorted(Path(pdf_dir).rglob("*.pdf"))
    groups: Dict[str, Dict[str, List[str]]] = {}
    for p in pdf_paths:
        stem = p.stem.lower()
        key = re.sub(
            r"(^|[_\-\s])(si|supp|suppl|supplement|supplementary)([_\-\s]|$)",
            " ",
            stem,
        )
        key = re.sub(
            r"supporting[_\-\s]?information|supporting[_\-\s]?info", " ", key
        )
        key = re.sub(r"[_\-\s]+", " ", key).strip()
        if not key:
            key = stem
        groups.setdefault(key, {"main": [], "si": []})
        if _is_si_filename(p):
            groups[key]["si"].append(str(p))
        else:
            groups[key]["main"].append(str(p))
    items: List[Dict[str, str]] = []
    for key, g in groups.items():
        main_pdf = g["main"][0] if g["main"] else (g["si"][0] if g["si"] else "")
        si_pdf = g["si"][0] if g["main"] and g["si"] else ""
        file_id = sanitize_for_path(Path(main_pdf).stem if main_pdf else key)
        items.append({"file_id": file_id, "main_pdf": main_pdf, "si_pdf": si_pdf})
    return sorted(items, key=lambda x: x["file_id"])
