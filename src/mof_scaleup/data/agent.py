"""Step 2 — LLM Extraction.

``ExtractionAgent`` calls the LLM with schema-constrained output and
implements retry-with-feedback.  ``run_extraction`` is the public batch
runner that processes a directory of PDFs.

Provider selection
------------------
* ``provider="openai"`` (default, matches notebook) — uses the OpenAI
  Responses API via ``openai.OpenAI``.  Default model: ``gpt-5.4``.
* ``provider="anthropic"`` — uses the Anthropic Claude API via
  ``anthropic.Anthropic``.  Default model: ``claude-opus-4-5``.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from .schema import (
    ArticleExtraction,
    _compact_reagent_text,
    canonicalize_parsed,
    reagent_amounts_tuple,
    reagent_core_tuple,
    solvent_component_tuple,
)
from .prompts import EXTRACTION_SYSTEM_PROMPT, EXTRACTION_USER_TEMPLATE
from .pdf import (
    MAX_ARTICLE_CHARS,
    MAX_SI_CHARS,
    group_pdfs,
    keyword_focused_truncate,
    read_pdf_text,
    sanitize_for_path,
)
from ..cache import ExtractionCache, content_hash, file_content_hash

logger = logging.getLogger(__name__)

DEFAULT_OPENAI_MODEL = "gpt-5.4"
DEFAULT_ANTHROPIC_MODEL = "claude-opus-4-5"


def _resolve_prompts(
    prompt_version: Optional[str],
) -> Tuple[str, str]:
    """Return (system_prompt, user_template) for the given version.

    If *prompt_version* is ``None``, returns the original hardcoded
    constants.  Otherwise loads from the versioned prompt registry.
    """
    if prompt_version is None:
        return EXTRACTION_SYSTEM_PROMPT, EXTRACTION_USER_TEMPLATE
    from ..prompts import load_prompt
    p = load_prompt("extraction", version=prompt_version)
    return p["system_prompt"], p["user_template"]


# ---------------------------------------------------------------------------
# JSON extraction helper (used by the Anthropic path)
# ---------------------------------------------------------------------------
def _extract_json_block(text: str) -> str:
    """Return the outermost JSON object from *text*.

    Tries a fenced code block first (```json ... ```) then falls back to
    finding the first ``{`` and its matching ``}``.
    """

    def _extract_outer_object(candidate: str) -> str:
        start = candidate.find("{")
        if start == -1:
            raise ValueError("No JSON object found in model response")
        depth = 0
        for i, ch in enumerate(candidate[start:], start):
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return candidate[start : i + 1]
        raise ValueError("Malformed JSON: unmatched braces in model response")

    m = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    if m:
        return _extract_outer_object(m.group(1))
    return _extract_outer_object(text)


# ---------------------------------------------------------------------------
# ExtractionAgent (Step 2 core)
# ---------------------------------------------------------------------------
class ExtractionAgent:
    """LLM agent that extracts MOF synthesis records from PDF papers.

    Implements *retry-with-feedback*: when the model's response fails schema
    validation, the parse error is appended to the conversation history so the
    model can observe its own mistake and self-correct on the next attempt.

    Parameters
    ----------
    client:
        An ``openai.OpenAI`` instance (default) or ``anthropic.Anthropic``
        instance, depending on *provider*.
    model:
        Model identifier.  Defaults to ``gpt-5.4`` for OpenAI and
        ``claude-opus-4-5`` for Anthropic when left as ``None``.
    max_retries:
        Number of retry-with-feedback rounds after the first attempt.
    provider:
        ``"openai"`` (default, matches notebook) or ``"anthropic"``.

    Usage::

        from openai import OpenAI
        agent = ExtractionAgent(OpenAI())          # default: openai / gpt-5.4
        raw_text, parsed = agent.extract(file_id, main_pdf_path, si_pdf_path)
    """

    def __init__(
        self,
        client: Any,
        model: Optional[str] = None,
        max_retries: int = 2,
        provider: str = "openai",
        system_prompt: Optional[str] = None,
        user_template: Optional[str] = None,
    ) -> None:
        if provider not in ("anthropic", "openai"):
            raise ValueError(f"provider must be 'anthropic' or 'openai', got {provider!r}")
        self.client = client
        self.provider = provider
        self.model = model or (
            DEFAULT_ANTHROPIC_MODEL if provider == "anthropic" else DEFAULT_OPENAI_MODEL
        )
        self.max_retries = max_retries
        self.system_prompt = system_prompt or EXTRACTION_SYSTEM_PROMPT
        self.user_template = user_template or EXTRACTION_USER_TEMPLATE

    def extract(
        self,
        file_id: str,
        main_pdf: str,
        si_pdf: str = "",
    ) -> Tuple[str, ArticleExtraction]:
        """Extract synthesis records from a single paper.

        Returns ``(raw_output_text, parsed_ArticleExtraction)``.
        Raises the last exception if all attempts fail.
        """
        if self.provider == "anthropic":
            return self._extract_anthropic(file_id, main_pdf, si_pdf)
        return self._extract_openai(file_id, main_pdf, si_pdf)

    # ------------------------------------------------------------------
    def _extract_anthropic(
        self, file_id: str, main_pdf: str, si_pdf: str
    ) -> Tuple[str, ArticleExtraction]:
        """Anthropic path: send messages, parse JSON from response text."""
        main_text = read_pdf_text(main_pdf)
        si_text = read_pdf_text(si_pdf) if si_pdf else ""
        main_text = keyword_focused_truncate(main_text, MAX_ARTICLE_CHARS)
        si_text = keyword_focused_truncate(si_text, MAX_SI_CHARS)
        user_msg = self.user_template.format(
            file_id=file_id, article_text=main_text, si_text=si_text,
        )

        messages: List[Dict[str, str]] = [{"role": "user", "content": user_msg}]
        raw_text = ""
        last_err: Optional[Exception] = None

        for attempt in range(self.max_retries + 1):
            try:
                resp = self.client.messages.create(
                    model=self.model,
                    max_tokens=8096,
                    system=self.system_prompt,
                    messages=messages,
                )
                raw_text = resp.content[0].text.strip()
                raw_json = _extract_json_block(raw_text)
                parsed_obj = ArticleExtraction.model_validate_json(raw_json)
                parsed = canonicalize_parsed(parsed_obj)
                return raw_text, parsed
            except Exception as e:
                last_err = e
                if attempt < self.max_retries:
                    logger.warning(
                        "[%s] Anthropic attempt %d/%d failed: %s — retrying with error feedback",
                        file_id, attempt + 1, self.max_retries + 1, e,
                    )
                    messages.append({"role": "assistant", "content": raw_text or "[no output]"})
                    messages.append({
                        "role": "user",
                        "content": (
                            "Your previous output did not conform to the required JSON schema. "
                            f"The validation error was:\n\n{e}\n\n"
                            "Please output a corrected JSON object that strictly follows the "
                            "ArticleExtraction schema. Fix every schema violation and try again."
                        ),
                    })
                    time.sleep(1.0 * (attempt + 1))
        raise last_err  # type: ignore[misc]

    # ------------------------------------------------------------------
    def _extract_openai(
        self, file_id: str, main_pdf: str, si_pdf: str
    ) -> Tuple[str, ArticleExtraction]:
        """OpenAI path: use Responses API with structured output."""
        main_text = read_pdf_text(main_pdf)
        si_text = read_pdf_text(si_pdf) if si_pdf else ""
        main_text = keyword_focused_truncate(main_text, MAX_ARTICLE_CHARS)
        si_text = keyword_focused_truncate(si_text, MAX_SI_CHARS)
        user_msg = self.user_template.format(
            file_id=file_id, article_text=main_text, si_text=si_text,
        )

        conversation: List[Dict[str, str]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_msg},
        ]

        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self.client.responses.parse(
                    model=self.model,
                    input=conversation,
                    text_format=ArticleExtraction,
                )
                parsed = canonicalize_parsed(resp.output_parsed)
                raw_output = resp.output_text or json.dumps(
                    parsed.model_dump(), ensure_ascii=False
                )
                return raw_output, parsed
            except Exception as e:
                last_err = e
                if attempt < self.max_retries:
                    logger.warning(
                        "[%s] OpenAI attempt %d/%d failed: %s — retrying with error feedback",
                        file_id, attempt + 1, self.max_retries + 1, e,
                    )
                    conversation.append({
                        "role": "assistant",
                        "content": "[invalid output — schema validation failed]",
                    })
                    conversation.append({
                        "role": "user",
                        "content": (
                            "Your previous output did not conform to the required JSON schema. "
                            f"The validation error was:\n\n{e}\n\n"
                            "Please output a corrected JSON object that strictly follows the "
                            "ArticleExtraction schema. Fix every schema violation and try again."
                        ),
                    })
                    time.sleep(1.0 * (attempt + 1))
        raise last_err  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Excel / JSON helpers
# ---------------------------------------------------------------------------
def _to_excel_safe_text(val: Any) -> str:
    if val is None:
        return ""
    s = str(val)
    s = unicodedata.normalize("NFC", s)
    s = re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]", " ", s)
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def _empty_row(
    file_id: str,
    main_pdf: str,
    si_pdf: str,
    *,
    raw_output_path: str = "",
    parsed_json_path: str = "",
    article_title: str = "",
    article_doi: str = "",
    gram_flag: str = "",
    gram_evidence: str = "",
    status: str = "no_records",
    error: str = "",
) -> Dict[str, Any]:
    return {
        "file_id": file_id,
        "main_pdf": main_pdf,
        "si_pdf": si_pdf,
        "raw_output_path": raw_output_path,
        "parsed_json_path": parsed_json_path,
        "article_title": article_title,
        "article_doi": article_doi,
        "article_gram_scale_reported": gram_flag,
        "article_gram_scale_evidence": gram_evidence,
        "mof_name": "", "crystal_code": "", "procedure_text": "",
        "metal": "", "metal_abbr": "",
        "metal_amount_1_text": "", "metal_amount_1_value": "",
        "metal_amount_1_unit": "", "metal_amount_2_text": "",
        "metal_amount_2_value": "", "metal_amount_2_unit": "",
        "linker": "", "linker_abbr": "",
        "linker_amount_1_text": "", "linker_amount_1_value": "",
        "linker_amount_1_unit": "", "linker_amount_2_text": "",
        "linker_amount_2_value": "", "linker_amount_2_unit": "",
        "modulator": "", "modulator_abbr": "",
        "modulator_amount_1_text": "", "modulator_amount_1_value": "",
        "modulator_amount_1_unit": "", "modulator_amount_2_text": "",
        "modulator_amount_2_value": "", "modulator_amount_2_unit": "",
        "other_reagents_text": "",
        "metal_linker_ratio_text": "", "metal_linker_ratio_value": "",
        "metal_linker_ratio_source": "",
        "solvent_system_text": "", "solvent_ratio_basis": "",
        "solvent_1_name": "", "solvent_1_abbr": "",
        "solvent_1_amount_text": "", "solvent_1_ml": "", "solvent_1_ratio": "",
        "solvent_2_name": "", "solvent_2_abbr": "",
        "solvent_2_amount_text": "", "solvent_2_ml": "", "solvent_2_ratio": "",
        "solvent_3_name": "", "solvent_3_abbr": "",
        "solvent_3_amount_text": "", "solvent_3_ml": "", "solvent_3_ratio": "",
        "temperature_c": "", "temperature_c_text": "",
        "time_h": "", "time_text": "",
        "vessel_type": "", "stirring": "",
        "washing_solvent": "", "washing_cycles": "",
        "activation_text": "", "activation_temp_c": "", "activation_time_h": "",
        "yield_percent": "", "yield_text": "",
        "product_mass_text": "", "product_mass_value": "",
        "product_mass_unit": "", "product_mass_g": "",
        "scale_label": "", "scalability_text": "",
        "scalability_rationale_text": "",
        "reference": article_doi or file_id,
        "status": status, "error": error,
    }


def flatten_rows(
    file_id: str,
    main_pdf: str,
    si_pdf: str,
    parsed_obj: ArticleExtraction,
    parsed_json_path: str,
    raw_output_path: str,
) -> List[Dict[str, Any]]:
    """Flatten an ArticleExtraction into tabular rows for Excel."""
    rows: List[Dict[str, Any]] = []
    gram_flag = getattr(parsed_obj, "gram_scale_reported", "") or ""
    gram_evidence = getattr(parsed_obj, "gram_scale_evidence", "") or ""
    article_title = getattr(parsed_obj, "article_title", "") or ""
    article_doi = getattr(parsed_obj, "article_doi", "") or ""

    for syn in parsed_obj.syntheses or []:
        row = _empty_row(
            file_id, main_pdf, si_pdf,
            raw_output_path=raw_output_path,
            parsed_json_path=parsed_json_path,
            article_title=article_title, article_doi=article_doi,
            gram_flag=gram_flag, gram_evidence=gram_evidence,
            status="ok", error="",
        )
        metal_name, metal_abbr = reagent_core_tuple(getattr(syn, "metal", None))
        m_a = reagent_amounts_tuple(getattr(syn, "metal", None))
        linker_name, linker_abbr = reagent_core_tuple(getattr(syn, "linker", None))
        l_a = reagent_amounts_tuple(getattr(syn, "linker", None))
        mod_name, mod_abbr = reagent_core_tuple(getattr(syn, "modulator", None))
        md_a = reagent_amounts_tuple(getattr(syn, "modulator", None))
        other_reagents = getattr(syn, "other_reagents", []) or []
        other_text = " ; ".join(
            [_compact_reagent_text(r) for r in other_reagents if _compact_reagent_text(r)]
        )
        ss = getattr(syn, "solvent_system", None)
        s1 = solvent_component_tuple(getattr(ss, "solvent_1", None))
        s2 = solvent_component_tuple(getattr(ss, "solvent_2", None))
        s3 = solvent_component_tuple(getattr(ss, "solvent_3", None))
        st = getattr(syn, "stoichiometry", None)
        cond = getattr(syn, "conditions", None)
        post = getattr(syn, "post_processing", None)
        scale = getattr(syn, "scale_evidence", None)

        row.update({
            "mof_name": getattr(syn, "mof_name", "") or "",
            "crystal_code": getattr(syn, "crystal_code", "") or "",
            "procedure_text": getattr(syn, "procedure_text", "") or "",
            "metal": metal_name, "metal_abbr": metal_abbr,
            "metal_amount_1_text": m_a[0], "metal_amount_1_value": m_a[1],
            "metal_amount_1_unit": m_a[2], "metal_amount_2_text": m_a[3],
            "metal_amount_2_value": m_a[4], "metal_amount_2_unit": m_a[5],
            "linker": linker_name, "linker_abbr": linker_abbr,
            "linker_amount_1_text": l_a[0], "linker_amount_1_value": l_a[1],
            "linker_amount_1_unit": l_a[2], "linker_amount_2_text": l_a[3],
            "linker_amount_2_value": l_a[4], "linker_amount_2_unit": l_a[5],
            "modulator": mod_name, "modulator_abbr": mod_abbr,
            "modulator_amount_1_text": md_a[0], "modulator_amount_1_value": md_a[1],
            "modulator_amount_1_unit": md_a[2], "modulator_amount_2_text": md_a[3],
            "modulator_amount_2_value": md_a[4], "modulator_amount_2_unit": md_a[5],
            "other_reagents_text": other_text,
            "metal_linker_ratio_text": getattr(st, "metal_linker_ratio_text", "") if st else "",
            "metal_linker_ratio_value": (
                getattr(st, "metal_linker_ratio_value", "")
                if st and getattr(st, "metal_linker_ratio_value", None) is not None
                else ""
            ),
            "metal_linker_ratio_source": getattr(st, "metal_linker_ratio_source", "") if st else "",
            "solvent_system_text": getattr(ss, "original_text", "") if ss else "",
            "solvent_ratio_basis": getattr(ss, "ratio_basis", "") if ss else "",
            "solvent_1_name": s1[0], "solvent_1_abbr": s1[1],
            "solvent_1_amount_text": s1[2], "solvent_1_ml": s1[3],
            "solvent_1_ratio": (
                getattr(ss, "solvent_1_ratio", "")
                if ss and getattr(ss, "solvent_1_ratio", None) is not None else ""
            ),
            "solvent_2_name": s2[0], "solvent_2_abbr": s2[1],
            "solvent_2_amount_text": s2[2], "solvent_2_ml": s2[3],
            "solvent_2_ratio": (
                getattr(ss, "solvent_2_ratio", "")
                if ss and getattr(ss, "solvent_2_ratio", None) is not None else ""
            ),
            "solvent_3_name": s3[0], "solvent_3_abbr": s3[1],
            "solvent_3_amount_text": s3[2], "solvent_3_ml": s3[3],
            "solvent_3_ratio": (
                getattr(ss, "solvent_3_ratio", "")
                if ss and getattr(ss, "solvent_3_ratio", None) is not None else ""
            ),
            "temperature_c": (
                getattr(cond, "temperature_c", "")
                if cond and getattr(cond, "temperature_c", None) is not None else ""
            ),
            "temperature_c_text": getattr(cond, "temperature_c_text", "") if cond else "",
            "time_h": (
                getattr(cond, "time_h", "")
                if cond and getattr(cond, "time_h", None) is not None else ""
            ),
            "time_text": getattr(cond, "time_text", "") if cond else "",
            "vessel_type": getattr(cond, "vessel_type", "") if cond else "",
            "stirring": getattr(cond, "stirring", "") if cond else "",
            "washing_solvent": getattr(post, "washing_solvent", "") if post else "",
            "washing_cycles": getattr(post, "washing_cycles", "") if post else "",
            "activation_text": getattr(post, "activation_text", "") if post else "",
            "activation_temp_c": (
                getattr(post, "activation_temp_c", "")
                if post and getattr(post, "activation_temp_c", None) is not None else ""
            ),
            "activation_time_h": (
                getattr(post, "activation_time_h", "")
                if post and getattr(post, "activation_time_h", None) is not None else ""
            ),
            "yield_percent": (
                getattr(syn, "yield_percent", "")
                if getattr(syn, "yield_percent", None) is not None else ""
            ),
            "yield_text": getattr(syn, "yield_text", "") or "",
            "product_mass_text": getattr(scale, "product_mass_text", "") if scale else "",
            "product_mass_value": (
                getattr(scale, "product_mass_value", "")
                if scale and getattr(scale, "product_mass_value", None) is not None else ""
            ),
            "product_mass_unit": getattr(scale, "product_mass_unit", "") if scale else "",
            "product_mass_g": (
                getattr(scale, "product_mass_g", "")
                if scale and getattr(scale, "product_mass_g", None) is not None else ""
            ),
            "scale_label": getattr(scale, "scale_label", "") if scale else "",
            "scalability_text": getattr(scale, "scalability_text", "") if scale else "",
            "scalability_rationale_text": getattr(scale, "scalability_rationale_text", "") if scale else "",
            "reference": getattr(syn, "reference", "") or article_doi or file_id,
        })
        rows.append(row)

    if not rows:
        rows.append(_empty_row(
            file_id, main_pdf, si_pdf,
            raw_output_path=raw_output_path,
            parsed_json_path=parsed_json_path,
            article_title=article_title, article_doi=article_doi,
            gram_flag=gram_flag, gram_evidence=gram_evidence,
            status="no_records", error="",
        ))
    return rows


def save_json_payloads(
    file_id: str,
    raw_output: str,
    parsed_obj: ArticleExtraction,
    out_dir: str,
) -> Dict[str, str]:
    base = Path(out_dir) / sanitize_for_path(file_id)
    base.mkdir(parents=True, exist_ok=True)
    raw_path = base / "raw_output.txt"
    raw_path.write_text(
        raw_output if isinstance(raw_output, str) else str(raw_output),
        encoding="utf-8",
    )
    parsed_path = base / "article_extraction.json"
    parsed_path.write_text(
        json.dumps(parsed_obj.model_dump(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {"raw_path": str(raw_path), "parsed_path": str(parsed_path)}


def _append_rows_excel(
    xlsx_path: str,
    rows: List[Dict[str, Any]],
    sheet_name: str = "data",
) -> Tuple[int, int]:
    if not rows:
        return (0, 0)
    from openpyxl import load_workbook

    existing_header = None
    if os.path.exists(xlsx_path) and os.path.getsize(xlsx_path) > 0:
        try:
            df0 = pd.read_excel(xlsx_path, sheet_name=sheet_name, nrows=0)
            existing_header = list(df0.columns)
        except Exception:
            pass

    expected_header = existing_header or list(rows[0].keys())
    expected_set = set(expected_header)
    cleaned: List[Dict[str, Any]] = []
    skipped = 0
    for r in rows:
        if set(r.keys()) != expected_set:
            skipped += 1
            continue
        cleaned.append({k: r.get(k, "") for k in expected_header})
    if not cleaned:
        return (0, skipped)

    df_out = pd.DataFrame(cleaned).fillna("")
    for c in df_out.columns:
        if df_out[c].dtype == object:
            df_out[c] = df_out[c].map(_to_excel_safe_text)

    if not os.path.exists(xlsx_path):
        with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
            df_out.to_excel(writer, sheet_name=sheet_name, index=False)
        return (len(df_out), skipped)

    wb = load_workbook(xlsx_path)
    if sheet_name in wb.sheetnames:
        ws = wb[sheet_name]
        startrow = ws.max_row
        with pd.ExcelWriter(
            xlsx_path, engine="openpyxl", mode="a", if_sheet_exists="overlay"
        ) as writer:
            df_out.to_excel(
                writer, sheet_name=sheet_name, index=False,
                header=False, startrow=startrow,
            )
    else:
        with pd.ExcelWriter(
            xlsx_path, engine="openpyxl", mode="a", if_sheet_exists="overlay"
        ) as writer:
            df_out.to_excel(writer, sheet_name=sheet_name, index=False)
    return (len(df_out), skipped)


def _already_done_file_ids(
    xlsx_path: str,
    json_out_dir: Optional[str] = None,
    sheet_name: str = "data",
) -> set:
    done: set = set()
    if os.path.exists(xlsx_path) and os.path.getsize(xlsx_path) > 0:
        try:
            df = pd.read_excel(xlsx_path, sheet_name=sheet_name)
            if "file_id" in df.columns:
                if "status" in df.columns:
                    df = df[df["status"].astype(str).isin(("ok", "no_records"))]
                done.update(df["file_id"].astype(str).str.strip().tolist())
        except Exception:
            pass
    if json_out_dir and os.path.isdir(json_out_dir):
        for sub in Path(json_out_dir).iterdir():
            if sub.is_dir() and (sub / "article_extraction.json").exists():
                done.add(sub.name)
    return done


# ---------------------------------------------------------------------------
# Batch runner
# ---------------------------------------------------------------------------
def _make_client(provider: str) -> Any:
    """Instantiate the appropriate API client for *provider*."""
    if provider == "anthropic":
        try:
            from anthropic import Anthropic
        except ImportError as exc:
            raise ImportError(
                "The 'anthropic' package is required for provider='anthropic'. "
                "Install it with: pip install anthropic"
            ) from exc
        return Anthropic()
    from openai import OpenAI
    return OpenAI()


def _process_item(
    item: Dict[str, str],
    model: Optional[str],
    json_out_dir: str,
    provider: str,
    system_prompt: Optional[str] = None,
    user_template: Optional[str] = None,
    cache: Optional[ExtractionCache] = None,
    prompt_version: Optional[str] = None,
) -> Dict[str, Any]:
    file_id = item["file_id"]
    main_pdf = item["main_pdf"]
    si_pdf = item["si_pdf"]
    row_t0 = time.perf_counter()
    logger.info("START [%s] on %s", file_id, threading.current_thread().name)

    # Resolve the concrete model name now, before any cache interaction.
    # ExtractionAgent resolves None to the provider default internally, so
    # keying on `model or ""` would make explicit `--model gpt-5.4` and
    # omitted `--model` miss each other's cache entries, and would also let
    # stale entries be reused if the default model changes.
    effective_model = model or (
        DEFAULT_ANTHROPIC_MODEL if provider == "anthropic" else DEFAULT_OPENAI_MODEL
    )

    # Derive a stable prompt identifier from the actual prompt text rather
    # than from the CLI flag value.  When --prompt-version is omitted the flag
    # is "" but the built-in prompts can still change; a content hash of the
    # effective text ensures any such edit invalidates cached outputs.
    effective_prompt_key = content_hash(
        (system_prompt or "") + (user_template or "")
    )[:16]

    try:
        # --- cache lookup (file-content-hash based) ------------------------
        # file_content_hash hashes raw PDF bytes: cheaper than PDF-text parsing
        # and free from the string-concatenation collision risk of
        # content_hash(main_text + si_text).
        chash: Optional[str] = None
        if cache is not None:
            chash = file_content_hash(main_pdf, si_pdf)
            hit = cache.get(
                file_id, chash,
                model=effective_model, provider=provider, prompt_version=effective_prompt_key,
            )
            if hit is not None:
                try:
                    raw_output, parsed_dict = hit
                    parsed = ArticleExtraction.model_validate(parsed_dict)
                    parsed = canonicalize_parsed(parsed)
                    paths = save_json_payloads(file_id, raw_output, parsed, json_out_dir)
                    rows = flatten_rows(
                        file_id, main_pdf, si_pdf, parsed,
                        paths["parsed_path"], paths["raw_path"],
                    )
                    synth_count = len(parsed.syntheses or [])
                    logger.info("CACHE HIT [%s] (%s)", file_id, chash[:12])
                    return {
                        "file_id": file_id,
                        "rows": rows,
                        "synth_count": synth_count,
                        "status": "ok (cached)" if synth_count > 0 else "no_records (cached)",
                        "error": "",
                        "elapsed": time.perf_counter() - row_t0,
                    }
                except Exception as e:
                    logger.warning(
                        "Cache hit for %s failed validation (%s) — recomputing via LLM",
                        file_id, e,
                    )
                    # fall through to LLM extraction

        # --- LLM extraction ------------------------------------------------
        agent = ExtractionAgent(
            _make_client(provider),
            model=effective_model,
            max_retries=2,
            provider=provider,
            system_prompt=system_prompt,
            user_template=user_template,
        )
        raw_output, parsed = agent.extract(file_id, main_pdf, si_pdf)
        paths = save_json_payloads(file_id, raw_output, parsed, json_out_dir)
        rows = flatten_rows(
            file_id, main_pdf, si_pdf, parsed,
            paths["parsed_path"], paths["raw_path"],
        )
        synth_count = len(parsed.syntheses or [])

        # --- cache store ---------------------------------------------------
        if cache is not None and chash is not None:
            try:
                cache.put(
                    file_id, chash, raw_output, parsed.model_dump(),
                    model=effective_model, provider=provider, prompt_version=effective_prompt_key,
                )
            except Exception as cache_err:
                logger.warning("Cache write failed for %s (ignored): %s", file_id, cache_err)

        return {
            "file_id": file_id,
            "rows": rows,
            "synth_count": synth_count,
            "status": "ok" if synth_count > 0 else "no_records",
            "error": "",
            "elapsed": time.perf_counter() - row_t0,
        }
    except Exception as e:
        logger.error("[ERROR] %s: %s", file_id, e)
        rows = [_empty_row(
            file_id, main_pdf, si_pdf, status="failed", error=str(e),
        )]
        return {
            "file_id": file_id,
            "rows": rows,
            "synth_count": 0,
            "status": "failed",
            "error": str(e),
            "elapsed": time.perf_counter() - row_t0,
        }


def run_extraction(
    pdf_dir: str,
    excel_out: str = "mof_scaleup_extraction.xlsx",
    model: Optional[str] = None,
    concurrency: int = 5,
    flush_every: int = 5,
    json_out_dir: str = "mof_scaleup_json",
    skip_existing: bool = True,
    provider: str = "openai",
    prompt_version: Optional[str] = None,
    cache_dir: Optional[str] = None,
) -> None:
    """Run the extraction agent over all PDFs in *pdf_dir*.

    Parameters
    ----------
    provider:
        ``"openai"`` (default, matches notebook) or ``"anthropic"``.
    model:
        Model identifier.  Defaults to ``gpt-5.4`` for OpenAI and
        ``claude-opus-4-5`` for Anthropic when ``None``.
    prompt_version:
        Optional version tag (e.g. ``"v1"``) to load prompts from the
        versioned registry instead of the hardcoded defaults.
    cache_dir:
        Optional directory for the JSON-file extraction cache.  When set,
        results are cached by content hash so that re-running on the same
        PDF content skips the LLM call.
    """
    # --- resolve optional prompt version -----------------------------------
    sys_prompt, usr_tmpl = _resolve_prompts(prompt_version)

    # --- optional extraction cache -----------------------------------------
    cache: Optional[ExtractionCache] = None
    if cache_dir is not None:
        cache = ExtractionCache(cache_dir)
        print(f"Extraction cache    : {cache_dir} ({cache.size} entries)")

    Path(json_out_dir).mkdir(parents=True, exist_ok=True)
    items = group_pdfs(pdf_dir)
    done = (
        _already_done_file_ids(excel_out, json_out_dir) if skip_existing else set()
    )
    pending = [it for it in items if it["file_id"] not in done]
    n_total = len(pending)
    print(f"Provider            : {provider}")
    print(f"Model               : {model or (DEFAULT_ANTHROPIC_MODEL if provider == 'anthropic' else DEFAULT_OPENAI_MODEL)}")
    if prompt_version:
        print(f"Prompt version      : {prompt_version}")
    print(f"Grouped items found : {len(items)}")
    print(f"Already extracted   : {len(items) - n_total}")
    print(f"Total to process    : {n_total}")
    if n_total == 0:
        print("Nothing to do.")
        return

    t0 = time.perf_counter()
    processed = 0
    buffer: List[Dict[str, Any]] = []

    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        futures = [
            ex.submit(
                _process_item, item, model, json_out_dir, provider,
                sys_prompt, usr_tmpl, cache, prompt_version,
            )
            for item in pending
        ]
        for fut in as_completed(futures):
            result = fut.result()
            buffer.extend(result["rows"])
            processed += 1
            avg_dt = (time.perf_counter() - t0) / processed
            eta = max(0.0, (n_total - processed) * avg_dt)
            print(
                f"[{processed}/{n_total}] {result['file_id']} "
                f"in {result['elapsed']:.2f}s, "
                f"syntheses={result['synth_count']}, "
                f"status={result['status']}, "
                f"ETA {eta / 60:.1f} min"
            )
            if len(buffer) >= flush_every:
                written, skipped = _append_rows_excel(excel_out, buffer)
                print(f"Flushed {written} row(s) to {excel_out} (skipped {skipped})")
                buffer = []

    if buffer:
        written, skipped = _append_rows_excel(excel_out, buffer)
        print(f"Final flush: {written} row(s) to {excel_out} (skipped {skipped})")

    total_dt = time.perf_counter() - t0
    print(
        f"Done. {processed}/{n_total} in {total_dt / 60:.1f} min "
        f"(avg {total_dt / max(processed, 1):.2f}s/item)"
    )
