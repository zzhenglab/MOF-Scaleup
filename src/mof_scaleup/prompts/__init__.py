"""Versioned prompt registry for MOF-Scaleup.

Prompts are stored as JSON files alongside this module, named
``{name}_v{N}.json``.  Each file contains:

* ``name``           – prompt family (``extraction`` or ``classification``)
* ``version``        – version tag (``v1``, ``v2``, …)
* ``description``    – one-line human summary
* ``system_prompt``  – the system-role text
* ``user_template``  – (extraction only) the user-message template with
  ``{file_id}``, ``{article_text}``, ``{si_text}`` placeholders

Usage::

    from mof_scaleup.prompts import load_prompt, list_versions

    # Latest extraction prompt (currently v1)
    p = load_prompt("extraction")
    p["system_prompt"]   # → str
    p["user_template"]   # → str

    # Specific version
    p = load_prompt("classification", version="v1")

    # List all available versions for a family
    list_versions("extraction")   # → ["v1"]

The original hardcoded constants in ``data.prompts`` and ``curate.prompts``
remain the runtime defaults.  This registry is an opt-in extension activated
via ``--prompt-version`` on the CLI or by passing prompt texts directly to
``ExtractionAgent`` / ``build_messages``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

_PROMPT_DIR = Path(__file__).resolve().parent


def list_versions(name: str) -> List[str]:
    """Return sorted version tags available for prompt family *name*.

    >>> list_versions("extraction")
    ['v1']
    """
    versions: List[str] = []
    for p in _PROMPT_DIR.glob(f"{name}_v*.json"):
        stem = p.stem  # e.g. "extraction_v1"
        tag = stem[len(name) + 1 :]  # e.g. "v1"
        versions.append(tag)
    # Always return a uniform (is_numeric: int, numeric_value: int, raw_tag: str)
    # tuple so numeric tags (v1, v2) sort before non-numeric ones without
    # raising TypeError when both kinds coexist.
    def _sort_key(v: str) -> tuple:
        tail = v.lstrip("v")
        if tail.isdigit():
            return (0, int(tail), v)
        return (1, 0, v)

    versions.sort(key=_sort_key)
    return versions


def load_prompt(name: str, version: Optional[str] = None) -> Dict[str, Any]:
    """Load a versioned prompt by *name* and optional *version*.

    If *version* is ``None``, the latest (highest-numbered) version is used.

    Returns a dict with at least ``name``, ``version``, ``description``,
    and ``system_prompt`` keys.  Extraction prompts also contain
    ``user_template``.

    Raises ``FileNotFoundError`` if the requested version does not exist.
    """
    if version is None:
        versions = list_versions(name)
        if not versions:
            raise FileNotFoundError(
                f"No prompt versions found for {name!r} in {_PROMPT_DIR}"
            )
        version = versions[-1]

    path = _PROMPT_DIR / f"{name}_{version}.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Prompt file not found: {path}. "
            f"Available versions: {list_versions(name)}"
        )
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


__all__ = ["list_versions", "load_prompt"]
