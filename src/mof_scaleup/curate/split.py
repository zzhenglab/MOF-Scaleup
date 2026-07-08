"""Step 5 — Paper-Level Splitting.

Stratified 70/15/15 split by paper group, JSONL generation for PU training
and four evaluation benchmarks.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .label import (
    REPEAT_MAP,
    build_messages,
    build_user_payload,
    choose_linker,
    choose_metal,
    clean_label,
    clean_text,
    mapped_eval_label,
    mapped_train_label,
    safe_group_id,
)

# ---------------------------------------------------------------------------
# Config defaults
# ---------------------------------------------------------------------------
DEFAULT_SEED = 42
DEFAULT_TRAIN_FRAC = 0.70
DEFAULT_VAL_FRAC = 0.15
DEFAULT_TEST_FRAC = 0.15


# ---------------------------------------------------------------------------
# Split helpers
# ---------------------------------------------------------------------------
def _maybe_stratify(labels: pd.Series) -> Optional[pd.Series]:
    vc = labels.value_counts(dropna=False)
    if len(vc) >= 2 and vc.min() >= 2:
        return labels
    return None


def _split_groups(
    group_df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 42,
) -> Tuple[Set[str], Set[str], Set[str]]:
    groups = group_df.sort_values("group_id").reset_index(drop=True)
    temp_frac = val_frac + test_frac
    strat1 = _maybe_stratify(groups["dominant_label"])
    train_g, temp_g = train_test_split(
        groups["group_id"], test_size=temp_frac,
        random_state=seed, stratify=strat1,
    )
    temp_meta = groups[groups["group_id"].isin(temp_g)].copy()
    strat2 = _maybe_stratify(temp_meta["dominant_label"])
    rel_test = test_frac / (val_frac + test_frac)
    val_g, test_g = train_test_split(
        temp_meta["group_id"], test_size=rel_test,
        random_state=seed, stratify=strat2,
    )
    return set(train_g), set(val_g), set(test_g)


# ---------------------------------------------------------------------------
# IO
# ---------------------------------------------------------------------------
def _write_jsonl(records: List[Dict[str, Any]], path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def prepare_dataset(
    data_path: str = "synthesis_protocols_dataset.xlsx",
    out_dir: str = "out",
    seed: int = DEFAULT_SEED,
    train_frac: float = DEFAULT_TRAIN_FRAC,
    val_frac: float = DEFAULT_VAL_FRAC,
    test_frac: float = DEFAULT_TEST_FRAC,
    keep_only_status_ok: bool = True,
    drop_if_linker_missing: bool = False,
    prompt_version: Optional[str] = None,
) -> Path:
    """Prepare train/eval JSONL files from the master Excel dataset.

    Parameters
    ----------
    prompt_version:
        Optional version tag (e.g. ``"v1"``) to load the classification
        system prompt from the versioned registry.  When ``None``, uses
        the hardcoded default.

    Returns the output directory.
    """
    total = train_frac + val_frac + test_frac
    if abs(total - 1.0) > 1e-6:
        raise ValueError(
            f"train_frac + val_frac + test_frac must sum to 1.0 "
            f"(got {train_frac} + {val_frac} + {test_frac} = {total:.6f})"
        )

    # --- resolve optional classification prompt version --------------------
    cls_prompt: Optional[str] = None
    if prompt_version is not None:
        from ..prompts import load_prompt
        p = load_prompt("classification", version=prompt_version)
        cls_prompt = p["system_prompt"]
        print(f"Classification prompt: version {prompt_version}")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_excel(data_path)
    print(f"Loaded rows: {len(df):,}")

    df["Scale_up Label"] = df["Scale_up Label"].apply(clean_label)
    df["group_id"] = df.apply(safe_group_id, axis=1)

    allowed = {"P_s", "P_a", "U", "N"}
    bad = ~df["Scale_up Label"].isin(allowed)
    if bad.any():
        print(f"Dropping {bad.sum():,} rows with invalid labels")
        df = df[~bad].copy()

    if keep_only_status_ok and "status" in df.columns:
        before = len(df)
        df = df[df["status"].apply(lambda x: (clean_text(x) or "").lower()) == "ok"].copy()
        print(f"Status filter kept {len(df):,} / {before:,}")

    # Drop rows missing metal
    df["metal_selected"] = df.apply(choose_metal, axis=1)
    df["linker_selected"] = df.apply(lambda r: choose_linker(r, drop_if_linker_missing), axis=1)
    missing_metal = df["metal_selected"].isna()
    df = df[~missing_metal].copy()
    print(f"Rows after metal filter: {len(df):,}")

    if drop_if_linker_missing:
        df = df[df["linker_selected"].notna()].copy()

    # Build payloads
    df["payload_json"] = df.apply(
        lambda r: json.dumps(build_user_payload(r), ensure_ascii=False), axis=1
    )

    # ---------------------------------------------------------------------------
    # Separate N before paper-group split.
    #
    # Rationale: N (expert-curated negatives) is withheld from training by the
    # PU framework regardless of which paper group it lands in.  Including N in
    # the paper-group 70/15/15 split causes ~70 % of N examples to fall in the
    # train group where they are silently discarded — never used for training,
    # never used for evaluation.  To avoid wasting these labels, N is split
    # independently (50 / 50 val / test) so all 161 negative examples contribute
    # to the gold benchmarks.
    # ---------------------------------------------------------------------------
    df_n    = df[df["Scale_up Label"] == "N"].copy()
    df_main = df[df["Scale_up Label"] != "N"].copy()
    print(f"Separating N before paper-group split: {len(df_n):,} N rows held out")

    # Group summary & split (P_s / P_a / U only)
    group_summary = (
        df_main.groupby("group_id", as_index=False)
        .apply(
            lambda g: pd.Series({
                "dominant_label": g["Scale_up Label"].value_counts().idxmax(),
                "n_rows": len(g),
            }),
            include_groups=False,
        )
        .reset_index(drop=True)
    )
    train_groups, val_groups, test_groups = _split_groups(
        group_summary, train_frac, val_frac, test_frac, seed,
    )

    def assign_split(gid: str) -> str:
        if gid in train_groups:
            return "train"
        if gid in val_groups:
            return "val"
        return "test"

    df_main["split"] = df_main["group_id"].apply(assign_split)

    # Split N independently 50 / 50 into val_gold and test_gold.
    # Use a deterministic shuffle derived from the same seed so results are
    # reproducible without affecting the paper-group RNG stream.
    rng_n = np.random.default_rng(seed + 1)
    n_idx = rng_n.permutation(len(df_n))
    half  = len(df_n) // 2
    df_n = df_n.reset_index(drop=True)
    df_n.loc[n_idx[:half],  "split"] = "val"
    df_n.loc[n_idx[half:],  "split"] = "test"
    print(
        f"N split independently: val={int((df_n['split']=='val').sum())}, "
        f"test={int((df_n['split']=='test').sum())}"
    )

    # Merge back
    df = pd.concat([df_main, df_n], ignore_index=True)

    print("\nLabel counts by split:")
    print(
        df.groupby(["split", "Scale_up Label"])
        .size()
        .unstack(fill_value=0)
        .sort_index()
    )

    # --- Training JSONL ---
    train_df = df[df["split"] == "train"].copy()
    train_core = train_df[train_df["Scale_up Label"].isin(["P_s", "P_a", "U"])].copy()
    train_core["train_label"] = train_core["Scale_up Label"].map(mapped_train_label)
    train_core["repeat_n"] = train_core["Scale_up Label"].map(REPEAT_MAP).fillna(0).astype(int)

    repeated: List[Dict[str, Any]] = []
    for _, row in train_core.iterrows():
        n_rep = int(row["repeat_n"])
        if n_rep <= 0:
            continue
        payload = build_user_payload(row)
        for _ in range(n_rep):
            repeated.append({"messages": build_messages(payload, row["train_label"], system_prompt=cls_prompt)})

    rng = np.random.default_rng(seed)
    rng.shuffle(repeated)
    _write_jsonl(repeated, out / "train_pu.jsonl")
    print(f"\nWrote {len(repeated):,} training examples -> {out / 'train_pu.jsonl'}")

    # --- Eval JSONL ---
    def _make_eval_record(row: pd.Series, bench: str) -> Dict[str, Any]:
        mapped = mapped_eval_label(row["Scale_up Label"])
        payload = build_user_payload(row)
        return {
            "example_id": str(row["Reaction_id"]),
            "file_id": clean_text(row["file_id"]) or "",
            "group_id": row["group_id"],
            "split": row["split"],
            "benchmark": bench,
            "original_label": row["Scale_up Label"],
            "messages": build_messages(payload, mapped, system_prompt=cls_prompt),
        }

    val_gold = df[(df["split"] == "val") & df["Scale_up Label"].isin(["P_s", "N"])]
    test_gold = df[(df["split"] == "test") & df["Scale_up Label"].isin(["P_s", "N"])]
    val_deploy = df[(df["split"] == "val") & df["Scale_up Label"].isin(["P_a", "U"])]
    test_deploy = df[(df["split"] == "test") & df["Scale_up Label"].isin(["P_a", "U"])]

    for name, subset, bench in [
        ("val_gold_pn.jsonl", val_gold, "gold_val"),
        ("test_gold_pn.jsonl", test_gold, "gold_test"),
        ("val_deploy_pu.jsonl", val_deploy, "deploy_val"),
        ("test_deploy_pu.jsonl", test_deploy, "deploy_test"),
    ]:
        recs = [_make_eval_record(r, bench) for _, r in subset.iterrows()]
        _write_jsonl(recs, out / name)
        print(f"Wrote {len(recs):,} eval examples -> {out / name}")

    # --- Save Excel summary ---
    xlsx_path = out / "prepared_protocols_with_split.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="all_rows_with_split", index=False)
    print(f"\nSaved prepared data: {xlsx_path}")

    return out
