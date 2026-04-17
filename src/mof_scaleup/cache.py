"""Lightweight JSON-file extraction cache for MOF-Scaleup.

Provides content-hash-based caching so that re-running extraction on the
same PDF content skips the (expensive) LLM call.  This is more precise
than the existing ``--skip-existing`` flag which checks only file IDs in
the output Excel; here we also detect *content changes* via SHA-256.

Usage::

    from mof_scaleup.cache import ExtractionCache

    cache = ExtractionCache("out/.extraction_cache")

    # Check cache before calling the LLM
    hit = cache.get(file_id, content_hash)
    if hit is not None:
        raw_output, parsed_obj = hit
    else:
        raw_output, parsed_obj = agent.extract(...)
        cache.put(file_id, content_hash, raw_output, parsed_obj)

Enable via ``--cache-dir`` on the CLI.  When not specified, no caching is
performed and the pipeline behaves identically to before.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger(__name__)


def content_hash(text: str) -> str:
    """Return a hex SHA-256 digest of *text*."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_content_hash(main_pdf: str, si_pdf: str = "") -> str:
    """Return a hex SHA-256 digest of the raw bytes of *main_pdf* and *si_pdf*.

    Hashing raw bytes is cheaper than parsing PDF text (no pypdf overhead).
    Each file's contribution is length-prefixed (8-byte big-endian) before its
    bytes so the boundary between files is unambiguous: ``(main=b'ab', si=b'')``
    and ``(main=b'a', si=b'b')`` cannot produce the same digest.
    """
    h = hashlib.sha256()
    for path in (main_pdf, si_pdf):
        data = Path(path).read_bytes() if path else b""
        h.update(len(data).to_bytes(8, "big"))
        h.update(data)
    return h.hexdigest()


def _safe_filename(name: str) -> str:
    """Sanitize *name* for use as a filename component."""
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name)[:120]


class ExtractionCache:
    """Thread-safe, JSON-file-based extraction cache.

    Layout on disk::

        cache_dir/
            _index.json          # {key: {file, timestamp, model, ...}}
            <file_id>_<hash>.json  # individual cache entries

    Each entry stores the raw LLM output and the parsed dict so that it
    can be reconstructed without re-importing Pydantic at load time.
    The caller is responsible for re-validating via
    ``ArticleExtraction.model_validate()``.
    """

    def __init__(self, cache_dir: str) -> None:
        self._dir = Path(cache_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._index_path = self._dir / "_index.json"
        self._lock = threading.Lock()
        self._index: Dict[str, Dict[str, Any]] = self._load_index()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _load_index(self) -> Dict[str, Dict[str, Any]]:
        if self._index_path.exists():
            try:
                with open(self._index_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except (json.JSONDecodeError, OSError) as e:
                logger.warning("Cache index corrupt, starting fresh: %s", e)
        return {}

    def _save_index(self) -> None:
        with open(self._index_path, "w", encoding="utf-8") as f:
            json.dump(self._index, f, ensure_ascii=False, indent=2)

    @staticmethod
    def _make_key(
        file_id: str,
        chash: str,
        *,
        model: str = "",
        provider: str = "",
        prompt_version: str = "",
    ) -> str:
        """Build a cache key that includes experiment context.

        Incorporating *model*, *provider*, and *prompt_version* prevents
        entries from different experimental configurations (different prompts,
        different models) from silently reusing each other's cached outputs.
        """
        return f"{provider}:{model}:{prompt_version}:{file_id}::{chash}"

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def get(
        self,
        file_id: str,
        chash: str,
        *,
        model: str = "",
        provider: str = "",
        prompt_version: str = "",
    ) -> Optional[Tuple[str, Dict[str, Any]]]:
        """Look up a cached extraction result.

        Returns ``(raw_output, parsed_dict)`` on hit, ``None`` on miss.
        The caller should pass ``parsed_dict`` to
        ``ArticleExtraction.model_validate()`` to get a Pydantic object.
        """
        key = self._make_key(
            file_id, chash, model=model, provider=provider, prompt_version=prompt_version
        )
        with self._lock:
            entry_meta = self._index.get(key)
        if entry_meta is None:
            return None

        entry_path = self._dir / entry_meta["file"]
        if not entry_path.exists():
            # Dangling index entry — remove it
            with self._lock:
                self._index.pop(key, None)
                self._save_index()
            return None

        try:
            with open(entry_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data["raw_output"], data["parsed"]
        except (json.JSONDecodeError, KeyError, OSError) as e:
            logger.warning("Cache entry unreadable for %s: %s — removing", file_id, e)
            with self._lock:
                self._index.pop(key, None)
                self._save_index()
            return None

    def put(
        self,
        file_id: str,
        chash: str,
        raw_output: str,
        parsed_dict: Dict[str, Any],
        *,
        model: str = "",
        provider: str = "",
        prompt_version: str = "",
    ) -> None:
        """Store an extraction result in the cache."""
        key = self._make_key(
            file_id, chash, model=model, provider=provider, prompt_version=prompt_version
        )
        # Include a short digest of the config context so that different
        # (provider, model, prompt_version) combinations write to distinct
        # files and can never overwrite each other's cached payloads.
        config_tag = hashlib.sha256(
            f"{provider}:{model}:{prompt_version}".encode()
        ).hexdigest()[:8]
        filename = f"{_safe_filename(file_id)}_{chash[:16]}_{config_tag}.json"

        entry = {
            "file_id": file_id,
            "content_hash": chash,
            "model": model,
            "provider": provider,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "raw_output": raw_output,
            "parsed": parsed_dict,
        }

        entry_path = self._dir / filename
        with self._lock:
            with open(entry_path, "w", encoding="utf-8") as f:
                json.dump(entry, f, ensure_ascii=False, indent=2)
            self._index[key] = {
                "file": filename,
                "model": model,
                "provider": provider,
                "prompt_version": prompt_version,
                "timestamp": entry["timestamp"],
            }
            self._save_index()

        logger.debug("Cached extraction for %s (%s)", file_id, chash[:12])

    def has(
        self,
        file_id: str,
        chash: str,
        *,
        model: str = "",
        provider: str = "",
        prompt_version: str = "",
    ) -> bool:
        """Check whether a cache entry exists (without loading it)."""
        key = self._make_key(
            file_id, chash, model=model, provider=provider, prompt_version=prompt_version
        )
        with self._lock:
            return key in self._index

    @property
    def size(self) -> int:
        """Number of entries in the index."""
        with self._lock:
            return len(self._index)

    def stats(self) -> Dict[str, Any]:
        """Return a summary dict for diagnostic logging."""
        with self._lock:
            return {
                "cache_dir": str(self._dir),
                "entries": len(self._index),
            }
