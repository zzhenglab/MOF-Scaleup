"""LLM-based planners for generating / augmenting JSON data files.

Classes
-------
PdfConfigPlanner
    Generates and extends ``focus_keywords`` in ``pdf_config.json`` via
    GPT-5.4.  Numeric parameters (char limits, window sizes …) are treated
    as engineering constants and preserved from the existing file or defaults.

SolventAliasPlanner
    Generates and extends the solvent alias table in ``solvent_aliases.json``
    via GPT-5.4.  Existing entries take precedence; the LLM fills the gaps.

Usage (CLI)
-----------
    # keyword planner
    python -m mof_scaleup.data.planners pdf  [--out PATH] [--target N] [--model M]

    # solvent alias planner
    python -m mof_scaleup.data.planners solvent [--out PATH] [--target N] [--model M]

Both planners lazy-import ``openai`` so the rest of the package stays
importable without the openai package installed.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Shared JSON extraction helpers
# ---------------------------------------------------------------------------

def _extract_json_object(text: str) -> str:
    """Return the outermost ``{…}`` from *text*, tolerating markdown fences."""
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if m:
        return m.group(1)
    start = text.find("{")
    if start == -1:
        raise ValueError("No JSON object found in model response")
    depth = 0
    for i, ch in enumerate(text[start:], start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    raise ValueError("Malformed JSON: unmatched braces in model response")


def _extract_json_array(text: str) -> str:
    """Return the outermost ``[…]`` from *text*, tolerating markdown fences."""
    m = re.search(r"```(?:json)?\s*(\[.*?\])\s*```", text, re.DOTALL)
    if m:
        return m.group(1)
    start = text.find("[")
    if start == -1:
        raise ValueError("No JSON array found in model response")
    depth = 0
    for i, ch in enumerate(text[start:], start):
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    raise ValueError("Malformed JSON: unmatched brackets in model response")


# ---------------------------------------------------------------------------
# PdfConfigPlanner
# ---------------------------------------------------------------------------

class PdfConfigPlanner:
    """Generate / augment ``pdf_config.json`` using GPT-5.4 as planner.

    Only ``focus_keywords`` is handed to the LLM — numeric parameters are
    engineering constants preserved from the existing file or from
    ``DEFAULT_NUMERIC``.

    Parameters
    ----------
    out_path:
        Destination file.  Defaults to ``pdf_config.json`` next to this module.
    target:
        Minimum number of keywords to request from the LLM.
    model:
        OpenAI model identifier.  Defaults to ``"gpt-5.4"``.

    Example
    -------
    ::

        from mof_scaleup.data.planners import PdfConfigPlanner
        PdfConfigPlanner(target=100).build()
    """

    DEFAULT_PATH: Path = Path(__file__).parent / "pdf_config.json"
    DEFAULT_TARGET: int = 80
    DEFAULT_MODEL: str = "gpt-5.4"

    DEFAULT_NUMERIC: Dict[str, Any] = {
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
    }

    _SYSTEM_PROMPT: str = (
        "You are an expert in metal-organic framework (MOF) synthesis and scientific "
        "literature mining. You produce machine-readable data in strict JSON format."
    )

    _USER_TEMPLATE: str = """\
Generate ≥{target} focus keywords (lowercase, ≤6 words each) for locating MOF \
synthesis information in academic PDFs via sliding-window extraction.

CATEGORIES TO COVER:
1. Experimental section headers  2. Reactor/vessel types (solvothermal, autoclave …)
3. Scale-up & quantity signals   4. Reagent/stoichiometry terms (mmol, equiv …)
5. Solvents & reaction media     6. Reaction conditions (T, time, stirring …)
7. Work-up & post-processing     8. Yield & characterization
9. Supporting-info markers       10. MOF-specific names & topologies
11. Mass/unit evidence (mg, g, kg …)

OUTPUT: a single JSON array of unique lowercase strings. No prose, no fences.
{examples_block}
EXISTING (preserve all, only add new):
{existing_keywords_json}
"""

    # ------------------------------------------------------------------
    def __init__(
        self,
        out_path: Optional[Path] = None,
        target: Optional[int] = None,
        model: Optional[str] = None,
    ) -> None:
        self.out_path: Path = Path(out_path) if out_path else self.DEFAULT_PATH
        self.target: int = target if target is not None else self.DEFAULT_TARGET
        self.model: str = model or self.DEFAULT_MODEL

    # ------------------------------------------------------------------
    def build(self) -> Dict[str, Any]:
        """Generate / augment ``out_path`` and return the full config dict."""
        existing: Dict[str, Any] = self._read_existing()
        existing_keywords: List[str] = existing.get("focus_keywords", [])
        n_existing = len(existing_keywords)

        logger.info(
            "[PdfConfigPlanner] Calling %s (existing=%d, target≥%d)…",
            self.model, n_existing, self.target,
        )
        print(
            f"[PdfConfigPlanner] Calling {self.model} "
            f"(existing keywords={n_existing}, target≥{self.target})…"
        )

        generated = self._call_llm(existing_keywords)

        # Merge: preserve existing order, append new unique entries
        seen = {kw.strip().lower() for kw in existing_keywords}
        merged: List[str] = list(existing_keywords)
        for kw in generated:
            key = kw.strip().lower()
            if key and key not in seen:
                merged.append(kw)
                seen.add(key)

        comment = existing.get(
            "_comment",
            (
                "Tunable parameters for pdf.py. "
                "focus_keywords is generated and extended by PdfConfigPlanner via GPT-5.4. "
                "Numeric parameters are engineering constants — edit manually if needed."
            ),
        )
        output: Dict[str, Any] = {"_comment": comment}
        for key, default_val in self.DEFAULT_NUMERIC.items():
            output[key] = existing.get(key, default_val)
        output["focus_keywords"] = merged

        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.out_path.write_text(
            json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"[PdfConfigPlanner] Wrote {len(merged)} focus_keywords to {self.out_path}")
        logger.info("Wrote %d focus_keywords to %s", len(merged), self.out_path)
        return output

    # ------------------------------------------------------------------
    def _read_existing(self) -> Dict[str, Any]:
        if not self.out_path.exists():
            return {}
        try:
            return json.loads(self.out_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Could not read %s: %s", self.out_path, exc)
            return {}

    def _call_llm(self, existing_keywords: List[str]) -> List[str]:
        from openai import OpenAI  # lazy import

        client = OpenAI()
        sample = existing_keywords[:10]
        examples_block = (
            "EXAMPLES (first 10 from existing file — match this style):\n"
            + json.dumps(sample, ensure_ascii=False, indent=2)
            + "\n"
        ) if sample else ""
        user_msg = self._USER_TEMPLATE.format(
            target=self.target,
            examples_block=examples_block,
            existing_keywords_json=json.dumps(
                existing_keywords, ensure_ascii=False, indent=2
            ),
        )
        resp = client.responses.create(
            model=self.model,
            input=[
                {"role": "system", "content": self._SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
        )
        raw: str = (resp.output_text or "").strip()
        arr_str = _extract_json_array(raw)
        result: List[Any] = json.loads(arr_str)
        return [str(kw).strip().lower() for kw in result if str(kw).strip()]


# ---------------------------------------------------------------------------
# SolventAliasPlanner
# ---------------------------------------------------------------------------

class SolventAliasPlanner:
    """Generate / augment ``solvent_aliases.json`` using GPT-5.4 as planner.

    Existing entries take precedence; the LLM fills gaps up to *target*.
    Comment keys (prefixed ``_``) are preserved across runs.

    Parameters
    ----------
    out_path:
        Destination file.  Defaults to ``solvent_aliases.json`` next to this
        module.
    target:
        Minimum number of non-comment alias entries to request from the LLM.
    model:
        OpenAI model identifier.  Defaults to ``"gpt-5.4"``.

    Example
    -------
    ::

        from src.data.planners import SolventAliasPlanner
        SolventAliasPlanner(target=150).build()
    """

    DEFAULT_PATH: Path = Path(__file__).parent / "solvent_aliases.json"
    DEFAULT_TARGET: int = 120
    DEFAULT_MODEL: str = "gpt-5.4"

    _SYSTEM_PROMPT: str = (
        "You are an expert in metal-organic framework (MOF) chemistry and synthesis. "
        "You produce machine-readable data in strict JSON format."
    )

    _USER_TEMPLATE: str = """\
Generate ≥{target} solvent alias entries commonly seen in MOF synthesis literature.

FORMAT: a single JSON object (no prose, no fences, no "_comment" key).
  key   = alias string (full name, abbreviation, or variant spelling)
  value = [canonical_full_name, canonical_abbreviation]
  If no standard abbreviation exists, repeat the full name.

CATEGORIES: common MOF solvents (water, DMF, DEF, DMAc, DMSO, alcohols …), \
halogenated, aromatic, ketones/esters/ethers, acid/amine modulators, \
fluorinated solvents, alternate IUPAC names and common misspellings.
{examples_block}
EXISTING (preserve all, only add new):
{existing_json}
"""

    # ------------------------------------------------------------------
    def __init__(
        self,
        out_path: Optional[Path] = None,
        target: Optional[int] = None,
        model: Optional[str] = None,
    ) -> None:
        self.out_path: Path = Path(out_path) if out_path else self.DEFAULT_PATH
        self.target: int = target if target is not None else self.DEFAULT_TARGET
        self.model: str = model or self.DEFAULT_MODEL

    # ------------------------------------------------------------------
    def build(self) -> Dict[str, Any]:
        """Generate / augment ``out_path`` and return the full alias dict."""
        existing_full: Dict[str, Any] = self._read_existing()
        existing_clean = {
            k: v for k, v in existing_full.items() if not k.startswith("_")
        }
        n_existing = len(existing_clean)

        logger.info(
            "[SolventAliasPlanner] Calling %s (existing=%d, target≥%d)…",
            self.model, n_existing, self.target,
        )
        print(
            f"[SolventAliasPlanner] Calling {self.model} "
            f"(existing={n_existing}, target≥{self.target})…"
        )

        generated = self._call_llm(existing_clean)

        # Merge: existing entries take precedence, LLM fills gaps
        merged: Dict[str, Any] = dict(existing_clean)
        for alias, val in generated.items():
            if alias not in merged:
                merged[alias] = val

        comment = existing_full.get(
            "_comment",
            (
                "Solvent alias table. Keys are human-readable aliases "
                "(case-insensitive, punctuation-tolerant). "
                "Values are [canonical_full_name, canonical_abbreviation]. "
                "Keys are normalized at load time via _normalize_key(), so spacing, "
                "hyphens, and case variants are all resolved automatically."
            ),
        )
        output: Dict[str, Any] = {"_comment": comment}
        output.update(merged)

        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.out_path.write_text(
            json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"[SolventAliasPlanner] Wrote {len(merged)} alias entries to {self.out_path}")
        logger.info("Wrote %d alias entries to %s", len(merged), self.out_path)
        return output

    # ------------------------------------------------------------------
    def _read_existing(self) -> Dict[str, Any]:
        if not self.out_path.exists():
            return {}
        try:
            return json.loads(self.out_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Could not read %s: %s", self.out_path, exc)
            return {}

    def _call_llm(
        self, existing_clean: Dict[str, Any]
    ) -> Dict[str, List[str]]:
        from openai import OpenAI  # lazy import

        client = OpenAI()
        sample = dict(list(existing_clean.items())[:10])
        examples_block = (
            "EXAMPLES (first 10 from existing file — match this style):\n"
            + json.dumps(sample, ensure_ascii=False, indent=2)
            + "\n"
        ) if sample else ""
        user_msg = self._USER_TEMPLATE.format(
            target=self.target,
            examples_block=examples_block,
            existing_json=json.dumps(existing_clean, ensure_ascii=False, indent=2),
        )
        resp = client.responses.create(
            model=self.model,
            input=[
                {"role": "system", "content": self._SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
        )
        raw: str = (resp.output_text or "").strip()
        obj_str = _extract_json_object(raw)
        result: Dict[str, Any] = json.loads(obj_str)
        validated: Dict[str, List[str]] = {}
        for alias, val in result.items():
            if isinstance(alias, str) and isinstance(val, list) and len(val) >= 2:
                validated[alias] = [str(val[0]), str(val[1])]
            else:
                logger.debug("Dropping malformed alias entry: %r → %r", alias, val)
        return validated


# ---------------------------------------------------------------------------
# CLI  (python -m src.data.planners pdf | solvent  [options])
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse
    import sys
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    parser = argparse.ArgumentParser(
        description="Run a data planner to build / augment a JSON data file via GPT-5.4.",
        epilog="Examples:\n"
               "  python -m src.data.planners pdf --target 100\n"
               "  python -m src.data.planners solvent --target 150",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "planner",
        choices=["pdf", "solvent"],
        help="Which planner to run: 'pdf' → PdfConfigPlanner, 'solvent' → SolventAliasPlanner",
    )
    parser.add_argument("--out", default=None, help="Override output file path")
    parser.add_argument("--target", type=int, default=None, help="Minimum entry count")
    parser.add_argument("--model", default="gpt-5.4", help="OpenAI model (default: gpt-5.4)")
    args = parser.parse_args()

    out = Path(args.out) if args.out else None
    if args.planner == "pdf":
        PdfConfigPlanner(out_path=out, target=args.target, model=args.model).build()
    else:
        SolventAliasPlanner(out_path=out, target=args.target, model=args.model).build()
