"""Benchmark dataset configuration for apple-to-apple baseline comparison.

This module pins the exact data splits and label mappings used to produce
every number in Table 1 of the ESU-MOF paper.

All baselines — statistical, rule-based, supervised ML, deep learning, and
zero-shot LLMs — are evaluated on the **identical** held-out test sets:

  Gold benchmark   : test_gold_pn.jsonl   (n = 73,  P_s vs N)
  Deploy benchmark : test_deploy_pu.jsonl (n = 367, P_a vs U)

Usage — run standalone to verify all files are present and print statistics::

    python eval/load_eval_data.py

Usage — import in other scripts::

    from eval.load_eval_data import SPLITS, load_splits, describe_splits
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, NamedTuple

# ---------------------------------------------------------------------------
# Paths  (all relative to github/ repo root, auto-resolved from this file)
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parent.parent   # github/
DATA_DIR  = REPO_ROOT / "out"                        # github/out/

# ── The five canonical JSONL splits ─────────────────────────────────────────
TRAIN_JSONL        = DATA_DIR / "train_pu.jsonl"        # 2508 records
VAL_GOLD_JSONL     = DATA_DIR / "val_gold_pn.jsonl"     #   65 records
VAL_DEPLOY_JSONL   = DATA_DIR / "val_deploy_pu.jsonl"   #  441 records
TEST_GOLD_JSONL    = DATA_DIR / "test_gold_pn.jsonl"    #   73 records
TEST_DEPLOY_JSONL  = DATA_DIR / "test_deploy_pu.jsonl"  #  367 records

# Convenient dict for iteration
SPLITS: Dict[str, Path] = {
    "train":       TRAIN_JSONL,
    "val_gold":    VAL_GOLD_JSONL,
    "val_deploy":  VAL_DEPLOY_JSONL,
    "test_gold":   TEST_GOLD_JSONL,
    "test_deploy": TEST_DEPLOY_JSONL,
}

# ── Label mappings used in every script ─────────────────────────────────────
# original_label values in the JSONL files:
#   P_s  — confirmed scale-up protocol  (gold positive)
#   P_a  — ancillary positive           (deploy positive)
#   U    — unlabeled / unlikely
#   N    — explicit negative (gold negative, withheld from training)
#
# Binary mapping for each benchmark:
#   Gold   (P_s vs N) : P_s → 1, N → 0  (use original_label)
#   Deploy (P_a vs U) : P_a → 1, U → 0  (use original_label)
#   Train              : P   → 1, U → 0  (use the "label" field, not original_label)
LABEL_GOLD   = {"pos": "P_s", "neg": "N"}
LABEL_DEPLOY = {"pos": "P_a", "neg": "U"}
LABEL_TRAIN  = {"pos": "P",   "neg": "U"}


# ---------------------------------------------------------------------------
# Data loading utility
# ---------------------------------------------------------------------------

def load_jsonl(path: Path) -> List[Dict]:
    """Load a JSONL split; return list of protocol dicts with metadata."""
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line.strip())
            msgs = obj["messages"]
            user_content = msgs[1]["content"]
            label = msgs[2]["content"]
            protocol = json.loads(user_content)
            rec = {
                "label":          label,
                "original_label": obj.get("original_label", label),
                "example_id":     obj.get("example_id", ""),
                "file_id":        obj.get("file_id", ""),
                "group_id":       obj.get("group_id", ""),
                "user_content":   user_content,
            }
            rec.update(protocol)
            records.append(rec)
    return records


def load_splits(data_dir: Path = DATA_DIR) -> Dict[str, List[Dict]]:
    """Load all five canonical splits from *data_dir*.

    Returns a dict with keys: train, val_gold, val_deploy, test_gold, test_deploy.
    """
    split_files = {
        "train":       data_dir / "train_pu.jsonl",
        "val_gold":    data_dir / "val_gold_pn.jsonl",
        "val_deploy":  data_dir / "val_deploy_pu.jsonl",
        "test_gold":   data_dir / "test_gold_pn.jsonl",
        "test_deploy": data_dir / "test_deploy_pu.jsonl",
    }
    return {name: load_jsonl(path) for name, path in split_files.items()}


# ---------------------------------------------------------------------------
# Validation & statistics
# ---------------------------------------------------------------------------

class SplitStats(NamedTuple):
    name: str
    path: Path
    n_total: int
    label_counts: Dict[str, int]
    pos_rate: float


def _count_labels(records: List[Dict], use_original: bool = True) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    field = "original_label" if use_original else "label"
    for r in records:
        lbl = r.get(field, "?")
        counts[lbl] = counts.get(lbl, 0) + 1
    return dict(sorted(counts.items()))


def compute_stats(data_dir: Path = DATA_DIR) -> List[SplitStats]:
    stats = []
    for name, path in SPLITS.items():
        data_dir_path = data_dir / path.name
        if not data_dir_path.exists():
            data_dir_path = path   # fall back to absolute default
        records = load_jsonl(data_dir_path)
        lc = _count_labels(records)
        pos = lc.get("P_s", 0) + lc.get("P_a", 0) + lc.get("P", 0)
        stats.append(SplitStats(
            name=name,
            path=data_dir_path,
            n_total=len(records),
            label_counts=lc,
            pos_rate=pos / len(records) if records else 0.0,
        ))
    return stats


def describe_splits(data_dir: Path = DATA_DIR) -> None:
    """Print a summary of all five splits to stdout."""
    print("=" * 70)
    print("ESU-MOF  Benchmark Data Splits")
    print(f"  Data directory: {data_dir}")
    print("=" * 70)

    header = f"  {'Split':<14}  {'N':>5}  {'Labels'}"
    print(header)
    print("  " + "-" * 60)

    all_ok = True
    for s in compute_stats(data_dir):
        exists = "✓" if s.path.exists() else "✗ MISSING"
        label_str = "  ".join(f"{k}:{v}" for k, v in s.label_counts.items())
        print(f"  {s.name:<14}  {s.n_total:>5}  {label_str}  {exists}")
        if not s.path.exists():
            all_ok = False

    print()
    print("    Gold benchmark   (P_s vs N) → test_gold_pn.jsonl    n=73")
    print("    Deploy benchmark (P_a vs U) → test_deploy_pu.jsonl  n=367")
    print("    All baselines evaluated on the SAME test files.")
    print()
    if all_ok:
        print("  All split files present. Ready to run baselines.")
    else:
        print("  ERROR: one or more split files are missing.")
        print(f"  Run:  mof-scaleup prepare --data-path synthesis_protocols_dataset.xlsx"
              f"  --out-dir {data_dir}")
    print("=" * 70)


def validate_splits(data_dir: Path = DATA_DIR) -> bool:
    """Return True if all five JSONL split files exist and are non-empty."""
    ok = True
    for name, path in SPLITS.items():
        p = data_dir / path.name
        if not p.exists() or p.stat().st_size == 0:
            print(f"[load_eval_data] MISSING or empty: {p}")
            ok = False
    return ok


# ---------------------------------------------------------------------------
# CLI — run standalone to verify and describe the benchmark data
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--data-dir", default=None,
                   help=f"Override data directory (default: {DATA_DIR})")
    args = p.parse_args()

    target = Path(args.data_dir) if args.data_dir else DATA_DIR
    describe_splits(target)
