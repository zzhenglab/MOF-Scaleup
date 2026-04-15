"""Step 3 — Protocol Normalization.

Pydantic schemas for structured MOF synthesis extraction, solvent
canonicalization, stoichiometry computation, and flattening helpers.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

logger = logging.getLogger(__name__)

from pydantic import BaseModel, ConfigDict, Field

# ---------------------------------------------------------------------------
# Base
# ---------------------------------------------------------------------------
NumOrText = Union[float, int, str, None]


class StrictBase(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------
# Reagent / solvent / condition sub-schemas
# ---------------------------------------------------------------------------
class ReportedAmounts(StrictBase):
    amount_1_text: Optional[str] = Field(
        default=None,
        description="First verbatim amount or concentration text exactly as reported.",
    )
    amount_1_value: Optional[float] = Field(
        default=None,
        description="Numeric value for the first reported quantity if extractable.",
    )
    amount_1_unit: Optional[str] = Field(
        default=None,
        description="Unit for the first reported quantity, e.g. mmol, mol, mg, g, mL.",
    )
    amount_2_text: Optional[str] = Field(
        default=None,
        description="Second verbatim amount or concentration text exactly as reported.",
    )
    amount_2_value: Optional[float] = Field(
        default=None,
        description="Numeric value for the second reported quantity if extractable.",
    )
    amount_2_unit: Optional[str] = Field(
        default=None,
        description="Unit for the second reported quantity.",
    )


class Reagent(StrictBase):
    name_full: Optional[str] = Field(
        default=None,
        description="Full chemical name exactly as written in the paper.",
    )
    abbreviation: Optional[str] = Field(
        default=None,
        description="Standard abbreviation if reported, otherwise empty.",
    )
    reported_amounts: ReportedAmounts = Field(
        ...,
        description="Up to two independently reported quantities for this reagent.",
    )


class SolventComponent(StrictBase):
    name_full: Optional[str] = Field(
        default=None,
        description="Canonical full solvent name.",
    )
    abbreviation: Optional[str] = Field(
        default=None,
        description="Standard solvent abbreviation if applicable.",
    )
    amount_text: Optional[str] = Field(
        default=None,
        description="Verbatim amount or volume text for this solvent as reported.",
    )
    amount_value_ml: Optional[float] = Field(
        default=None,
        description="Volume in mL if derivable for this solvent.",
    )


class SolventSystem(StrictBase):
    original_text: Optional[str] = Field(
        default=None,
        description="Short verbatim text for the solvent system exactly as reported.",
    )
    ratio_basis: Optional[str] = Field(
        default=None,
        description="Basis for solvent ratio if explicit, e.g. v/v, volume ratio.",
    )
    solvent_1: Optional[SolventComponent] = Field(default=None)
    solvent_1_ratio: Optional[float] = Field(default=None)
    solvent_2: Optional[SolventComponent] = Field(default=None)
    solvent_2_ratio: Optional[float] = Field(default=None)
    solvent_3: Optional[SolventComponent] = Field(default=None)
    solvent_3_ratio: Optional[float] = Field(default=None)


class Stoichiometry(StrictBase):
    metal_linker_ratio_text: Optional[str] = Field(
        default=None,
        description="Metal to linker ratio as short text, e.g. 1:1, 1:2.",
    )
    metal_linker_ratio_value: Optional[float] = Field(
        default=None,
        description="Numeric metal/linker molar ratio.",
    )
    metal_linker_ratio_source: Literal["explicit", "computed", "not_reported"] = Field(
        ...,
        description="Whether the ratio was explicitly reported, computed, or not reported.",
    )


class Conditions(StrictBase):
    temperature_c_text: Optional[str] = Field(default=None)
    temperature_c: Optional[float] = Field(default=None)
    time_text: Optional[str] = Field(default=None)
    time_h: Optional[float] = Field(default=None)
    vessel_type: Optional[str] = Field(default=None)
    stirring: Optional[str] = Field(default=None)


class PostProcessing(StrictBase):
    washing_solvent: Optional[str] = Field(default=None)
    washing_cycles: Optional[str] = Field(default=None)
    activation_text: Optional[str] = Field(default=None)
    activation_temp_c: Optional[float] = Field(default=None)
    activation_time_h: Optional[float] = Field(default=None)


class ScaleEvidence(StrictBase):
    product_mass_text: Optional[str] = Field(default=None)
    product_mass_value: Optional[float] = Field(default=None)
    product_mass_unit: Optional[str] = Field(default=None)
    product_mass_g: Optional[float] = Field(default=None)
    scale_label: Literal[
        "not_reported", "mg", "sub-gram", "gram", "multi-gram", "kilogram"
    ] = Field(...)
    scalability_text: Optional[str] = Field(default=None)
    scalability_rationale_text: Optional[str] = Field(default=None)


# ---------------------------------------------------------------------------
# Synthesis record
# ---------------------------------------------------------------------------
class SynthesisRecord(StrictBase):
    mof_name: Optional[str] = Field(default=None)
    crystal_code: Optional[str] = Field(default=None)
    procedure_text: Optional[str] = Field(default=None)
    metal: Optional[Reagent] = Field(default=None)
    linker: Optional[Reagent] = Field(default=None)
    modulator: Optional[Reagent] = Field(default=None)
    other_reagents: List[Reagent] = Field(default_factory=list)
    stoichiometry: Stoichiometry = Field(...)
    solvent_system: SolventSystem = Field(...)
    conditions: Conditions = Field(...)
    post_processing: PostProcessing = Field(...)
    yield_percent: Optional[float] = Field(default=None)
    yield_text: Optional[str] = Field(default=None)
    scale_evidence: ScaleEvidence = Field(...)
    reference: str = Field(...)


class ArticleExtraction(StrictBase):
    article_title: Optional[str] = Field(default=None)
    article_doi: Optional[str] = Field(default=None)
    syntheses: List[SynthesisRecord] = Field(default_factory=list)
    gram_scale_reported: Literal["yes", "no"] = Field(...)
    gram_scale_evidence: Optional[str] = Field(default=None)


# ---------------------------------------------------------------------------
# Solvent canonicalization
# ---------------------------------------------------------------------------

# Minimum number of non-comment entries expected in solvent_aliases.json.
# If the file is absent or has fewer entries the LLM builder is triggered.
MIN_ALIAS_ENTRIES: int = 25


def _normalize_key(s: str) -> str:
    s = (s or "").strip().lower()
    s = s.replace("\u03b1", "a").replace("\u03b2", "b")
    s = s.replace("\u03bc", "u").replace("\u00b5", "u")
    s = re.sub(r"[\s\-_/,.;:()]+", "", s)
    return s


def _count_alias_entries(json_path: Path) -> int:
    """Return the number of non-comment entries in *json_path*, or 0 on error."""
    if not json_path.exists():
        return 0
    try:
        raw = json.loads(json_path.read_text(encoding="utf-8"))
        return sum(1 for k in raw if not k.startswith("_"))
    except Exception:
        return 0


def _load_solvent_aliases() -> Dict[str, Tuple[str, str]]:
    """Ensure solvent_aliases.json is present and sufficiently populated,
    then return a normalized-key lookup dict.

    Logic
    -----
    1. Count non-comment entries in the JSON (0 if file is missing / unreadable).
    2. If count < MIN_ALIAS_ENTRIES, invoke ``SolventAliasPlanner`` from
       ``planners`` to call GPT-5.4 and augment the file.
    3. Parse and return the (now up-to-date) JSON as a dict keyed by
       _normalize_key(alias).
    """
    json_path = Path(__file__).parent / "solvent_aliases.json"
    n_existing = _count_alias_entries(json_path)

    if n_existing < MIN_ALIAS_ENTRIES:
        logger.info(
            "solvent_aliases.json has %d entries (MIN_ALIAS_ENTRIES=%d); "
            "invoking LLM builder…",
            n_existing, MIN_ALIAS_ENTRIES,
        )
        try:
            from .planners import SolventAliasPlanner  # noqa: PLC0415
            SolventAliasPlanner(out_path=json_path, target=MIN_ALIAS_ENTRIES + 20).build()
        except Exception as exc:  # network error, missing API key, etc.
            logger.warning(
                "LLM alias builder failed (%s); proceeding with %d existing entries.",
                exc, n_existing,
            )

    if not json_path.exists():
        logger.warning("solvent_aliases.json not found; solvent canonicalization disabled.")
        return {}

    try:
        raw: Dict[str, list] = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Could not parse solvent_aliases.json: %s", exc)
        return {}

    return {
        _normalize_key(alias): (entry[0], entry[1])
        for alias, entry in raw.items()
        if not alias.startswith("_") and isinstance(entry, list) and len(entry) >= 2
    }


SOLVENT_ALIAS_TO_CANONICAL: Dict[str, Tuple[str, str]] = {}
_alias_initialized: bool = False


def _ensure_aliases() -> None:
    """Lazy-initialize the alias table on first use (not at import time)."""
    global SOLVENT_ALIAS_TO_CANONICAL, _alias_initialized
    if _alias_initialized:
        return
    _alias_initialized = True
    SOLVENT_ALIAS_TO_CANONICAL = _load_solvent_aliases()


def canonicalize_solvent_component(
    comp: Optional[SolventComponent],
) -> Optional[SolventComponent]:
    if comp is None:
        return None
    _ensure_aliases()
    name_key = _normalize_key(comp.name_full or "")
    abbr_key = _normalize_key(comp.abbreviation or "")
    canonical = SOLVENT_ALIAS_TO_CANONICAL.get(
        name_key, SOLVENT_ALIAS_TO_CANONICAL.get(abbr_key)
    )
    if canonical:
        comp.name_full = canonical[0]
        comp.abbreviation = canonical[1]
    return comp


def compact_solvent_system(
    ss: Optional[SolventSystem],
) -> Optional[SolventSystem]:
    if ss is None:
        return ss
    slots = [
        (canonicalize_solvent_component(ss.solvent_1), ss.solvent_1_ratio),
        (canonicalize_solvent_component(ss.solvent_2), ss.solvent_2_ratio),
        (canonicalize_solvent_component(ss.solvent_3), ss.solvent_3_ratio),
    ]
    cleaned = []
    for comp, ratio in slots:
        is_empty = comp is None or (
            (comp.name_full or "").strip() == ""
            and (comp.abbreviation or "").strip() == ""
            and (comp.amount_text or "").strip() == ""
        )
        if not is_empty:
            cleaned.append((comp, ratio))
    while len(cleaned) < 3:
        cleaned.append((None, None))
    ss.solvent_1, ss.solvent_1_ratio = cleaned[0]
    ss.solvent_2, ss.solvent_2_ratio = cleaned[1]
    ss.solvent_3, ss.solvent_3_ratio = cleaned[2]
    count_present = sum(1 for comp, _ in cleaned if comp is not None)
    if count_present == 1:
        ss.solvent_1_ratio = 1.0
        ss.solvent_2_ratio = None
        ss.solvent_3_ratio = None
    if ss.solvent_2 is None:
        ss.solvent_2_ratio = None
    if ss.solvent_3 is None:
        ss.solvent_3_ratio = None
    return ss


# ---------------------------------------------------------------------------
# Stoichiometry helpers
# ---------------------------------------------------------------------------
def _parse_ratio_text_to_value(text: Optional[str]) -> Optional[float]:
    if not text:
        return None
    m = re.search(r"(\d+(?:\.\d+)?)\s*[:/]\s*(\d+(?:\.\d+)?)", text)
    if not m:
        return None
    a, b = float(m.group(1)), float(m.group(2))
    return a / b if b != 0 else None


def _normalize_ml_ratio_text(ratio_value: float) -> str:
    if ratio_value <= 0:
        return ""
    if abs(ratio_value - 1.0) < 1e-9:
        return "1:1"
    if ratio_value < 1:
        return f"1:{(1.0 / ratio_value):.6g}"
    return f"{ratio_value:.6g}:1"


def _unit_to_mol_factor(unit: Optional[str]) -> Optional[float]:
    u = _normalize_key(unit or "")
    if u in {"umol", "μmol"}:
        u = "umol"
    if u == "mol":
        return 1.0
    if u == "mmol":
        return 1e-3
    if u == "umol":
        return 1e-6
    return None


def _first_molar_amount_in_mol(r: Optional[Reagent]) -> Optional[float]:
    if not r or not getattr(r, "reported_amounts", None):
        return None
    a = r.reported_amounts
    for value, unit in [
        (a.amount_1_value, a.amount_1_unit),
        (a.amount_2_value, a.amount_2_unit),
    ]:
        if value is None:
            continue
        factor = _unit_to_mol_factor(unit)
        if factor is not None:
            return float(value) * factor
    return None


def canonicalize_parsed(parsed_obj: ArticleExtraction) -> ArticleExtraction:
    """Post-process an extraction: canonicalize solvents, compute ratios."""
    for syn in parsed_obj.syntheses or []:
        syn.solvent_system = compact_solvent_system(
            getattr(syn, "solvent_system", None)
        )
        st = syn.stoichiometry
        if st.metal_linker_ratio_value is None and st.metal_linker_ratio_text:
            parsed_val = _parse_ratio_text_to_value(st.metal_linker_ratio_text)
            if parsed_val is not None:
                st.metal_linker_ratio_value = parsed_val

        if st.metal_linker_ratio_source != "explicit":
            metal_mol = _first_molar_amount_in_mol(getattr(syn, "metal", None))
            linker_mol = _first_molar_amount_in_mol(getattr(syn, "linker", None))
            if metal_mol is not None and linker_mol is not None and linker_mol > 0:
                ratio_value = metal_mol / linker_mol
                if st.metal_linker_ratio_value is None:
                    st.metal_linker_ratio_value = ratio_value
                if not st.metal_linker_ratio_text:
                    st.metal_linker_ratio_text = _normalize_ml_ratio_text(ratio_value)
                st.metal_linker_ratio_source = "computed"
            elif not st.metal_linker_ratio_text and st.metal_linker_ratio_value is None:
                st.metal_linker_ratio_source = "not_reported"

        if syn.yield_text and syn.yield_percent is None:
            m = re.search(r"(\d+(?:\.\d+)?)\s*%", syn.yield_text)
            if m:
                try:
                    syn.yield_percent = float(m.group(1))
                except Exception:
                    pass

        if not syn.reference:
            syn.reference = parsed_obj.article_doi or ""

    if parsed_obj.gram_scale_reported == "no":
        for syn in parsed_obj.syntheses or []:
            se = getattr(syn, "scale_evidence", None)
            if not se:
                continue
            if se.scale_label in {"gram", "multi-gram", "kilogram"}:
                parsed_obj.gram_scale_reported = "yes"
                if not parsed_obj.gram_scale_evidence:
                    parsed_obj.gram_scale_evidence = (
                        se.scalability_text or se.product_mass_text or ""
                    )
                break
            if se.product_mass_g is not None and se.product_mass_g >= 1.0:
                parsed_obj.gram_scale_reported = "yes"
                if not parsed_obj.gram_scale_evidence:
                    parsed_obj.gram_scale_evidence = se.product_mass_text or ""
                break

    return parsed_obj


# ---------------------------------------------------------------------------
# Flattening helpers (for Excel export)
# ---------------------------------------------------------------------------
def _compact_reagent_text(r: Optional[Reagent]) -> str:
    if not r:
        return ""
    a = getattr(r, "reported_amounts", None)
    parts = [getattr(r, "name_full", "") or "", getattr(r, "abbreviation", "") or ""]
    if a:
        if a.amount_1_text:
            parts.append(a.amount_1_text)
        if a.amount_2_text:
            parts.append(a.amount_2_text)
    return " | ".join([p for p in parts if p])


def reagent_core_tuple(r: Optional[Reagent]) -> Tuple[str, str]:
    if not r:
        return ("", "")
    return (getattr(r, "name_full", "") or "", getattr(r, "abbreviation", "") or "")


def reagent_amounts_tuple(
    r: Optional[Reagent],
) -> Tuple[Any, Any, Any, Any, Any, Any]:
    if not r or not getattr(r, "reported_amounts", None):
        return ("", "", "", "", "", "")
    a = r.reported_amounts
    return (
        a.amount_1_text or "",
        a.amount_1_value if a.amount_1_value is not None else "",
        a.amount_1_unit or "",
        a.amount_2_text or "",
        a.amount_2_value if a.amount_2_value is not None else "",
        a.amount_2_unit or "",
    )


def solvent_component_tuple(
    s: Optional[SolventComponent],
) -> Tuple[str, str, Any, Any]:
    if not s:
        return ("", "", "", "")
    return (
        getattr(s, "name_full", "") or "",
        getattr(s, "abbreviation", "") or "",
        getattr(s, "amount_text", "") or "",
        (
            getattr(s, "amount_value_ml", "")
            if getattr(s, "amount_value_ml", None) is not None
            else ""
        ),
    )
