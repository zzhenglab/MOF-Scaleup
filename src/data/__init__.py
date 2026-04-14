"""Data Engineering — Steps 1–3 of the ESU-MOF workflow.

1. **Literature Retrieval** (`pdf`): PDF reading, keyword-focused truncation,
   main/SI grouping.
2. **LLM Extraction** (`agent`): ``ExtractionAgent`` calls an LLM with
   schema-constrained output and retry-with-feedback.
3. **Protocol Normalization** (`schema`): Pydantic schemas, solvent
   canonicalization, stoichiometry computation.
"""

from .agent import ExtractionAgent, run_extraction
from .schema import ArticleExtraction, canonicalize_parsed
from .pdf import group_pdfs, keyword_focused_truncate, read_pdf_text

__all__ = [
    "ExtractionAgent",
    "run_extraction",
    "ArticleExtraction",
    "canonicalize_parsed",
    "group_pdfs",
    "keyword_focused_truncate",
    "read_pdf_text",
   ]
