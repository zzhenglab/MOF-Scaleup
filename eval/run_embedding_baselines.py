"""
Embedding-based ML baselines for ScaleMOF (Reviewer 1, Major 6 response).

Addresses the reviewer's concern that classical ML baselines used restricted
14-dimensional hand-crafted features while the LLM received the full text
representation.  Here, the same user-facing protocol text is encoded with
OpenAI's text-embedding-3-small (1536-dim), and then fed to the same
supervised ML models (LR, RF, GB) used in run_classical_baselines.py.

This provides an information-matched comparison:
  - Classical ML  : 14 hand-crafted tabular features   (run_classical_baselines.py)
  - Embedding ML  : 1536-dim dense semantic vectors    (this script)
  - Fine-tuned LLM: same text, full generative scoring (evaluate_finetuned.py)

Usage::

    # First run (calls OpenAI API, caches embeddings to disk):
    python eval/run_embedding_baselines.py

    # Subsequent runs reuse the cache (no API calls):
    python eval/run_embedding_baselines.py

    # Force re-embedding (ignore cache):
    python eval/run_embedding_baselines.py --no-cache

    # Custom data directory:
    python eval/run_embedding_baselines.py --data-dir /path/to/out

Cost estimate (text-embedding-3-small @ $0.02 / 1M tokens):
  3,568 records x ~250 tokens/record = ~892,000 tokens -> ~$0.018 (< 2 cents)
  Embeddings are cached after the first run; subsequent runs are free.

Outputs are written to <data-dir>/embedding_results/:
  embedding_gold_metrics.csv    -- gold benchmark (P_s vs N)
  embedding_deploy_metrics.csv  -- deployment benchmark (P_a vs U)
  embedding_combined_table.csv  -- side-by-side with tabular-ML results
  embeddings_cache.npz          -- cached vectors (avoids re-calling API)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from openai import OpenAI
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_SCRIPT_DIR   = Path(__file__).resolve().parent
_REPO_ROOT    = _SCRIPT_DIR.parent
_DEFAULT_DATA = _REPO_ROOT / "out"

EMBED_MODEL  = "text-embedding-3-small"   # 1536-dim, $0.02/1M tokens
EMBED_DIM    = 1536
BATCH_SIZE   = 100    # records per API call (max 2048)
SLEEP_RETRY  = 5      # seconds between retries on rate-limit

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# JSONL helpers
# ---------------------------------------------------------------------------

def load_jsonl(path: Path) -> List[Dict]:
    """Load a JSONL file into a list of dicts."""
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def extract_text(record: Dict) -> str:
    """Return the user-facing protocol text from a JSONL record.

    Uses the 'user' message content, which is a JSON payload containing
    all synthesis fields (metal, linker, solvent, temperature, etc.).
    This is identical to what the fine-tuned LLM receives.
    """
    for msg in record.get("messages", []):
        if msg.get("role") == "user":
            return msg.get("content", "")
    return ""


def get_labels(records: List[Dict], pos_labels: Tuple[str, ...] = ("P_s", "P_a")) -> np.ndarray:
    """Return binary labels from eval JSONL records (uses 'original_label' field)."""
    return np.array([
        1 if record.get("original_label", "") in pos_labels else 0
        for record in records
    ])


def get_train_labels(records: List[Dict]) -> np.ndarray:
    """Return binary labels from training JSONL records.

    Training records do not have an 'original_label' field; the label is
    stored in the assistant message content ('P' = positive, 'U' = unlabeled).
    """
    labels = []
    for record in records:
        assistant_text = ""
        for msg in record.get("messages", []):
            if msg.get("role") == "assistant":
                assistant_text = msg.get("content", "").strip().upper()
                break
        labels.append(1 if assistant_text == "P" else 0)
    return np.array(labels)


# ---------------------------------------------------------------------------
# Embedding with disk cache
# ---------------------------------------------------------------------------

def _embed_batch(client: OpenAI, texts: List[str]) -> np.ndarray:
    """Embed a batch of texts; retry once on rate-limit errors."""
    for attempt in range(3):
        try:
            response = client.embeddings.create(model=EMBED_MODEL, input=texts)
            return np.array([item.embedding for item in response.data], dtype=np.float32)
        except Exception as exc:
            if attempt < 2:
                print(f"  [warn] embedding API error ({exc}), retrying in {SLEEP_RETRY}s...")
                time.sleep(SLEEP_RETRY)
            else:
                raise


def embed_records(
    records: List[Dict],
    cache_path: Path,
    split_name: str,
    client: OpenAI,
    use_cache: bool = True,
) -> np.ndarray:
    """Return (n, 1536) embedding matrix for *records*, using disk cache."""
    cache_key = f"emb_{split_name}"

    # --- try loading from cache ---
    if use_cache and cache_path.exists():
        data = np.load(cache_path, allow_pickle=True)
        if cache_key in data:
            cached = data[cache_key]
            if cached.shape == (len(records), EMBED_DIM):
                print(f"  [{split_name}] loaded {len(records)} embeddings from cache")
                return cached

    # --- compute via API ---
    print(f"  [{split_name}] embedding {len(records)} records via API...")
    texts = [extract_text(r) for r in records]
    all_embs: List[np.ndarray] = []

    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start: start + BATCH_SIZE]
        emb   = _embed_batch(client, batch)
        all_embs.append(emb)
        end = min(start + BATCH_SIZE, len(texts))
        print(f"    {end}/{len(texts)} done")

    matrix = np.vstack(all_embs)

    # --- write / update cache ---
    existing: Dict[str, np.ndarray] = {}
    if cache_path.exists():
        existing = dict(np.load(cache_path, allow_pickle=True))
    existing[cache_key] = matrix
    np.savez(cache_path, **existing)
    print(f"  [{split_name}] cached to {cache_path}")

    return matrix


# ---------------------------------------------------------------------------
# ML models
# ---------------------------------------------------------------------------

_MODELS = {
    "LR (embedding)": LogisticRegression(
        max_iter=1000, C=1.0, solver="saga", n_jobs=-1,
    ),
    "RF (embedding)": RandomForestClassifier(
        n_estimators=300, max_depth=None, random_state=42, n_jobs=-1,
    ),
    "GB (embedding)": GradientBoostingClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.8, random_state=42,
    ),
}


def fit_predict(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test:  np.ndarray,
) -> Dict[str, np.ndarray]:
    """Fit each model on training embeddings; return dict of predicted probs."""
    scaler  = StandardScaler()
    Xtr     = scaler.fit_transform(X_train)
    Xte     = scaler.transform(X_test)

    results: Dict[str, np.ndarray] = {}
    for name, clf in _MODELS.items():
        clf.fit(Xtr, y_train)
        if hasattr(clf, "predict_proba"):
            probs = clf.predict_proba(Xte)[:, 1]
        else:
            probs = clf.decision_function(Xte)
        results[name] = probs
    return results


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def gold_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict:
    """Classification metrics for gold benchmark (P_s vs N)."""
    threshold = 0.5
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "Bal. Acc.": round(balanced_accuracy_score(y_true, y_pred) * 100, 1),
        "F1":        round(f1_score(y_true, y_pred, zero_division=0) * 100, 1),
        "MCC":       round(matthews_corrcoef(y_true, y_pred) * 100, 1),
        "ROC-AUC":   round(roc_auc_score(y_true, y_prob) * 100, 1),
    }


def deploy_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict:
    """Ranking metrics for deployment benchmark (P_a vs U)."""
    order = np.argsort(-y_prob)
    p_at_10 = float(y_true[order[:10]].mean()) * 100 if len(order) >= 10 else float("nan")
    return {
        "ROC-AUC": round(roc_auc_score(y_true, y_prob) * 100, 1),
        "AP":      round(average_precision_score(y_true, y_prob) * 100, 1),
        "P@10":    round(p_at_10, 1),
    }


def precision_at_k(y_true: np.ndarray, y_prob: np.ndarray, k: int) -> float:
    order = np.argsort(-y_prob)
    return float(y_true[order[:k]].mean()) * 100 if len(order) >= k else float("nan")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(data_dir: Path, use_cache: bool = True) -> None:
    out_dir = data_dir / "embedding_results"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "embeddings_cache.npz"

    client = OpenAI()  # reads OPENAI_API_KEY from environment

    # ── Load all JSONL splits ────────────────────────────────────────────────
    print("Loading JSONL splits...")
    train_recs      = load_jsonl(data_dir / "train_pu.jsonl")
    val_gold_recs   = load_jsonl(data_dir / "val_gold_pn.jsonl")
    test_gold_recs  = load_jsonl(data_dir / "test_gold_pn.jsonl")
    val_dep_recs    = load_jsonl(data_dir / "val_deploy_pu.jsonl")
    test_dep_recs   = load_jsonl(data_dir / "test_deploy_pu.jsonl")

    print(f"  train={len(train_recs)}, val_gold={len(val_gold_recs)}, "
          f"test_gold={len(test_gold_recs)}, val_deploy={len(val_dep_recs)}, "
          f"test_deploy={len(test_dep_recs)}")

    # ── Compute / load embeddings ────────────────────────────────────────────
    print("\nEmbedding records (cache:", cache_path, ")")
    splits = [
        ("train",       train_recs),
        ("val_gold",    val_gold_recs),
        ("test_gold",   test_gold_recs),
        ("val_deploy",  val_dep_recs),
        ("test_deploy", test_dep_recs),
    ]
    emb: Dict[str, np.ndarray] = {}
    for name, recs in splits:
        emb[name] = embed_records(recs, cache_path, name, client, use_cache)

    # ── Build labels ─────────────────────────────────────────────────────────
    # Training: label is in the assistant message ('P' or 'U'), not original_label
    y_train     = get_train_labels(train_recs)
    # Gold benchmark: P_s vs N
    y_vg        = get_labels(val_gold_recs,  pos_labels=("P_s",))
    y_tg        = get_labels(test_gold_recs, pos_labels=("P_s",))
    # Deploy benchmark: P_a vs U
    y_vd        = get_labels(val_dep_recs,   pos_labels=("P_a",))
    y_td        = get_labels(test_dep_recs,  pos_labels=("P_a",))

    # ── Train and evaluate ───────────────────────────────────────────────────
    print("\nFitting models on training embeddings...")
    gold_preds   = fit_predict(emb["train"], y_train, emb["test_gold"])
    deploy_preds = fit_predict(emb["train"], y_train, emb["test_deploy"])

    # ── Collect results ──────────────────────────────────────────────────────
    gold_rows, deploy_rows = [], []

    for model_name in _MODELS:
        g = gold_metrics(y_tg, gold_preds[model_name])
        d = deploy_metrics(y_td, deploy_preds[model_name])
        gold_rows.append({"model": model_name, **g})
        deploy_rows.append({"model": model_name, **d})

    gold_df   = pd.DataFrame(gold_rows).set_index("model")
    deploy_df = pd.DataFrame(deploy_rows).set_index("model")

    # ── Print results ────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print(f"GOLD BENCHMARK  (test_gold, n={len(test_gold_recs)})")
    print("=" * 60)
    print(gold_df.to_string())

    print("\n" + "=" * 60)
    print(f"DEPLOYMENT BENCHMARK  (test_deploy, n={len(test_dep_recs)})")
    print("=" * 60)
    print(deploy_df.to_string())

    # ── Save CSVs ────────────────────────────────────────────────────────────
    gold_df.to_csv(out_dir / "embedding_gold_metrics.csv")
    deploy_df.to_csv(out_dir / "embedding_deploy_metrics.csv")
    print(f"\nResults saved to {out_dir}")

    # ── Combined table: tabular ML vs embedding ML ───────────────────────────
    tabular_gold_path = data_dir / "classical_results" / "gold_metrics.csv"
    if tabular_gold_path.exists():
        tab = pd.read_csv(tabular_gold_path, index_col=0)
        combined = pd.concat([tab, gold_df], axis=0)
        combined.to_csv(out_dir / "embedding_combined_table.csv")
        print("Combined table (tabular + embedding) saved.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run embedding-based ML baselines for ScaleMOF (R1-M6)."
    )
    p.add_argument(
        "--data-dir", type=Path, default=_DEFAULT_DATA,
        help="Directory containing the JSONL splits (default: <repo>/out)",
    )
    p.add_argument(
        "--no-cache", action="store_true",
        help="Ignore existing embedding cache and re-call the API",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    if not args.data_dir.exists():
        print(f"Error: data directory not found: {args.data_dir}")
        sys.exit(1)
    run(data_dir=args.data_dir, use_cache=not args.no_cache)
