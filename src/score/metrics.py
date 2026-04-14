"""Metric functions, logprob extraction, and label helpers for evaluation."""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)


# ---------------------------------------------------------------------------
# Label helpers
# ---------------------------------------------------------------------------
def y_true_gold(df: pd.DataFrame) -> np.ndarray:
    return (df["original_label"] == "P_s").astype(int).to_numpy()


def y_true_deploy(df: pd.DataFrame) -> np.ndarray:
    return (df["original_label"] == "P_a").astype(int).to_numpy()


# ---------------------------------------------------------------------------
# Ranking helpers
# ---------------------------------------------------------------------------
def precision_at_k(y_true: np.ndarray, score: np.ndarray, k: int) -> float:
    order = np.argsort(-score)
    top = order[:k]
    return float(np.mean(y_true[top])) if len(top) > 0 else np.nan


def recall_at_k(y_true: np.ndarray, score: np.ndarray, k: int) -> float:
    total_pos = int(np.sum(y_true))
    if total_pos == 0:
        return np.nan
    order = np.argsort(-score)
    return float(np.sum(y_true[order[:k]]) / total_pos)


def first_positive_rank(y_true: np.ndarray, score: np.ndarray) -> float:
    order = np.argsort(-score)
    idx = np.where(y_true[order] == 1)[0]
    return int(idx[0] + 1) if len(idx) > 0 else np.nan


# ---------------------------------------------------------------------------
# Threshold search
# ---------------------------------------------------------------------------
def choose_threshold(
    y_true: np.ndarray, scores: np.ndarray, grid_size: int = 401
) -> Tuple[float, float]:
    best_thr, best_bal = 0.5, -1.0
    for thr in np.linspace(0.0, 1.0, grid_size):
        pred = (scores >= thr).astype(int)
        try:
            bal = balanced_accuracy_score(y_true, pred)
        except Exception:
            bal = -1.0
        if bal > best_bal:
            best_bal = bal
            best_thr = float(thr)
    return best_thr, best_bal


# ---------------------------------------------------------------------------
# Gold benchmark metrics
# ---------------------------------------------------------------------------
def gold_metrics(
    df: pd.DataFrame, score_col: str, threshold: float
) -> Dict[str, float]:
    sub = df.dropna(subset=[score_col]).copy()
    y = y_true_gold(sub)
    s = sub[score_col].to_numpy(dtype=float)
    pred = (s >= threshold).astype(int)

    out: Dict[str, Any] = {
        "n": int(len(sub)),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "mcc": float(matthews_corrcoef(y, pred)),
        "brier": float(brier_score_loss(y, s)),
    }
    p, r, f1, _ = precision_recall_fscore_support(
        y, pred, average="binary", zero_division=0
    )
    out.update({"precision": float(p), "recall": float(r), "f1": float(f1)})

    if len(np.unique(y)) == 2:
        out["roc_auc"] = float(roc_auc_score(y, s))
        out["pr_auc"] = float(average_precision_score(y, s))
    else:
        out["roc_auc"] = np.nan
        out["pr_auc"] = np.nan
    return out


# ---------------------------------------------------------------------------
# Deployment benchmark metrics
# ---------------------------------------------------------------------------
def deploy_metrics_pooled(
    df: pd.DataFrame, score_col: str, ks: Tuple[int, ...] = (10, 25, 50)
) -> Dict[str, float]:
    sub = df.dropna(subset=[score_col]).copy()
    y = y_true_deploy(sub)
    s = sub[score_col].to_numpy(dtype=float)

    out: Dict[str, Any] = {
        "n": int(len(sub)),
        "n_pos": int(np.sum(y)),
        "first_positive_rank": first_positive_rank(y, s),
    }
    if len(np.unique(y)) == 2:
        out["ap"] = float(average_precision_score(y, s))
        out["roc_auc"] = float(roc_auc_score(y, s))
    else:
        out["ap"] = np.nan
        out["roc_auc"] = np.nan

    for k in ks:
        out[f"precision_at_{k}"] = precision_at_k(y, s, k)
        out[f"recall_at_{k}"] = recall_at_k(y, s, k)
    return out


def deploy_metrics_by_file(df: pd.DataFrame, score_col: str) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    sub = df.dropna(subset=[score_col]).copy()
    for file_id, g in sub.groupby("file_id"):
        y = y_true_deploy(g)
        s = g[score_col].to_numpy(dtype=float)
        if len(np.unique(y)) < 2:
            continue
        order = np.argsort(-s)
        pos_idx = np.where(y[order] == 1)[0]
        first_rank: Any = int(pos_idx[0] + 1) if len(pos_idx) > 0 else np.nan
        rows.append({
            "file_id": file_id,
            "n_rows": int(len(g)),
            "n_pos": int(np.sum(y)),
            "ap": float(average_precision_score(y, s)),
            "roc_auc": float(roc_auc_score(y, s)),
            "first_positive_rank": first_rank,
            "mrr": 1.0 / first_rank if pd.notna(first_rank) and first_rank > 0 else np.nan,
            "top1_hit": 1 if first_rank == 1 else 0,
            "top3_hit": 1 if pd.notna(first_rank) and first_rank <= 3 else 0,
            "top5_hit": 1 if pd.notna(first_rank) and first_rank <= 5 else 0,
        })
    return pd.DataFrame(rows)


def summarize_file_level(df_file: pd.DataFrame, split_name: str) -> pd.DataFrame:
    if len(df_file) == 0:
        return pd.DataFrame([{
            "set": split_name, "n_files": 0,
            "mean_ap": np.nan, "mean_roc_auc": np.nan, "mean_mrr": np.nan,
            "top1_hit_rate": np.nan, "top3_hit_rate": np.nan, "top5_hit_rate": np.nan,
        }])
    return pd.DataFrame([{
        "set": split_name,
        "n_files": int(len(df_file)),
        "mean_ap": float(df_file["ap"].mean()),
        "mean_roc_auc": float(df_file["roc_auc"].mean()),
        "mean_mrr": float(df_file["mrr"].mean()),
        "top1_hit_rate": float(df_file["top1_hit"].mean()),
        "top3_hit_rate": float(df_file["top3_hit"].mean()),
        "top5_hit_rate": float(df_file["top5_hit"].mean()),
    }])


# ---------------------------------------------------------------------------
# Bootstrap CI
# ---------------------------------------------------------------------------
def bootstrap_gold_metrics(
    df: pd.DataFrame, score_col: str, threshold: float,
    n_boot: int = 1000, seed: int = 7,
) -> pd.DataFrame:
    sub = df.dropna(subset=[score_col]).copy().reset_index(drop=True)
    if len(sub) == 0:
        return pd.DataFrame()
    rng = np.random.default_rng(seed)
    rows: List[Dict[str, float]] = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(sub), len(sub))
        boot = sub.iloc[idx].copy()
        if len(np.unique(y_true_gold(boot))) < 2:
            continue
        rows.append(gold_metrics(boot, score_col, threshold))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Logprob extraction
# ---------------------------------------------------------------------------
def _norm_tok(tok: str) -> str:
    return re.sub(r"\s+", "", tok).upper()


def extract_logprobs_debug(choice_obj: Any, chosen_label: str) -> Dict[str, Any]:
    """Extract P(P) and P(U) from the model's logprobs at the label token."""
    out: Dict[str, Any] = {
        "all_output_tokens": [],
        "target_found": False,
        "target_token_index": None,
        "target_token_raw": None,
        "target_token_norm": None,
        "target_token_logprob": None,
        "target_top_logprobs_raw": [],
        "matched_lp_P": None,
        "matched_lp_U": None,
        "prob_P": None,
        "prob_U": None,
        "chosen_is_argmax": None,
        "warning_pred_vs_prob": None,
    }
    lp = getattr(choice_obj, "logprobs", None)
    if not lp or not getattr(lp, "content", None):
        return out

    for idx, tok in enumerate(lp.content):
        out["all_output_tokens"].append({
            "index": idx,
            "raw": getattr(tok, "token", ""),
            "repr": repr(getattr(tok, "token", "")),
            "norm": _norm_tok(getattr(tok, "token", "")),
            "logprob": getattr(tok, "logprob", None),
        })

    target_item = target_idx = None
    for idx, tok in enumerate(lp.content):
        norm = _norm_tok(getattr(tok, "token", ""))
        if norm in ("P", "U") and norm == chosen_label:
            target_item, target_idx = tok, idx
            break
    if target_item is None:
        for idx, tok in enumerate(lp.content):
            if _norm_tok(getattr(tok, "token", "")) in ("P", "U"):
                target_item, target_idx = tok, idx
                break
    if target_item is None:
        return out

    out.update({
        "target_found": True,
        "target_token_index": target_idx,
        "target_token_raw": getattr(target_item, "token", ""),
        "target_token_norm": _norm_tok(getattr(target_item, "token", "")),
        "target_token_logprob": getattr(target_item, "logprob", None),
    })

    alts = getattr(target_item, "top_logprobs", None) or []
    for alt in alts:
        out["target_top_logprobs_raw"].append({
            "raw": getattr(alt, "token", ""),
            "repr": repr(getattr(alt, "token", "")),
            "norm": _norm_tok(getattr(alt, "token", "")),
            "logprob": getattr(alt, "logprob", None),
        })

    matched_lp_P: Optional[float] = None
    matched_lp_U: Optional[float] = None
    target_lp = getattr(target_item, "logprob", None)
    target_norm = _norm_tok(getattr(target_item, "token", ""))
    if target_lp is not None:
        if target_norm == "P":
            matched_lp_P = target_lp
        elif target_norm == "U":
            matched_lp_U = target_lp
    for alt in alts:
        alt_lp = getattr(alt, "logprob", None)
        alt_norm = _norm_tok(getattr(alt, "token", ""))
        if alt_lp is None:
            continue
        if alt_norm == "P" and (matched_lp_P is None or alt_lp > matched_lp_P):
            matched_lp_P = alt_lp
        elif alt_norm == "U" and (matched_lp_U is None or alt_lp > matched_lp_U):
            matched_lp_U = alt_lp

    out["matched_lp_P"] = matched_lp_P
    out["matched_lp_U"] = matched_lp_U

    if matched_lp_P is not None and matched_lp_U is not None:
        m = max(matched_lp_P, matched_lp_U)
        pP = math.exp(matched_lp_P - m)
        pU = math.exp(matched_lp_U - m)
        den = pP + pU
        if den > 0:
            out["prob_P"] = pP / den
            out["prob_U"] = pU / den
        out["chosen_is_argmax"] = (
            matched_lp_P >= matched_lp_U if chosen_label == "P"
            else matched_lp_U >= matched_lp_P
        )
        if chosen_label == "P" and matched_lp_P < matched_lp_U:
            out["warning_pred_vs_prob"] = "WARNING: pred P but lp_P < lp_U"
        elif chosen_label == "U" and matched_lp_U < matched_lp_P:
            out["warning_pred_vs_prob"] = "WARNING: pred U but lp_U < lp_P"
    return out


def parse_pred_label(text: str) -> str:
    m = re.search(r"[PU]", (text or "").upper())
    return m.group(0) if m else ""
