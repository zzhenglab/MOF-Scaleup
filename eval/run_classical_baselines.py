"""
Classical baselines for ScaleMOF scalability prediction.

Covers all non-neural baselines in the comparison table:

  Group A — Statistical (no training signal, averaged over 100 seeds):
    · Random          — independent Bernoulli(0.5) per example
    · Stratified random — Bernoulli(p_train) per example
    · Majority class  — always predict the training majority label

  Group B — Rule-based (operate on raw protocol fields, no fitting):
    · Rule: water solvent     — predict P iff solvent contains water
    · Rule: composite heuristic — weighted score across six domain features

  Group C — Supervised ML on engineered tabular features (sklearn):
    · Logistic Regression
    · Random Forest
    · Gradient Boosting

Groups A–C share the same pre-processing path (JSON → featurize() →
StandardScaler → predict) and the same evaluation logic, so they live
in one script. Deep-learning and LLM baselines are in separate scripts.

Two benchmarks:
  · Gold     (P_s vs N,  n = 73)  — classification metrics
  · Deploy   (P_a vs U,  n = 367) — ranking / retrieval metrics

Usage (from anywhere — paths are resolved relative to this file)::

    python eval/run_classical_baselines.py
    python eval/run_classical_baselines.py --group A     # statistical only
    python eval/run_classical_baselines.py --group B     # rule-based only
    python eval/run_classical_baselines.py --group C     # supervised ML only

Outputs are written to <data-dir>/classical_results/ by default.
"""

from __future__ import annotations

import argparse
import json
import re
import warnings
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

from load_eval_data import load_jsonl

_DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "out"

_ML_COLS = ["temperature", "num_solvents", "has_modulator", "common_metal"]

warnings.filterwarnings("ignore")
np.random.seed(42)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

# load_jsonl imported from load_eval_data


# ---------------------------------------------------------------------------
# Feature engineering (shared by Groups A, B, C)
# ---------------------------------------------------------------------------

def _parse_num(s: str) -> float:
    if not s or s == "unknown":
        return np.nan
    m = re.search(r"([\d.]+)", str(s))
    return float(m.group(1)) if m else np.nan


def _has_water(solvent: str) -> int:
    return 1 if solvent and "water" in solvent.lower() else 0


def _has_stirring(stir: str) -> int:
    if not stir:
        return 0
    low = stir.lower()
    if low in (
        "unknown", "static", "undisturbed", "without stirring", "not stirred"):
        return 0
    return 1 if "stirr" in low else 0


def _vessel_score(v: str) -> int:
    v = v.lower()
    if any(k in v for k in ("reactor", "flask", "round-bottom", "round bottom",
                             "reflux", "beaker")):
        return 2
    if any(k in v for k in ("autoclave", "teflon", "parr", "steel")):
        return 1
    if any(k in v for k in ("vial", "scintillation")):
        return -1
    return 0


def _common_metal(m: str) -> int:
    kws = ["zirconium", "zrocl", "zr(", "copper", "cu(", "zinc", "zn(",
           "aluminum", "aluminium", "al(", "iron", "fe(", "fecl", "chromium", "cr("]
    return 1 if any(k in m.lower() for k in kws) else 0


def _common_linker(li: str) -> int:
    kws = ["dicarboxylic", "terephthalic", "bdc", "trimesic", "btc",
           "2-methylimidazole", "imidazole", "fumaric"]
    return 1 if any(k in li.lower() for k in kws) else 0


def featurize(records: List[Dict]) -> pd.DataFrame:
    """Convert protocol records into a 14-column feature matrix."""
    rows = []
    for r in records:
        solv  = r.get("solvent", "") or ""
        mod   = r.get("modulator", "") or ""
        stir  = r.get("stirring", "") or ""
        ves   = r.get("vessel", "") or ""
        metal = r.get("metal", "") or ""
        linker = r.get("linker", "") or ""
        rows.append({
            "temperature":   _parse_num(r.get("temperature", "")),
            "time_h":        _parse_num(r.get("time", "")),
            "yield_pct":     _parse_num(r.get("yield_percent", "")),
            "has_water":     _has_water(solv),
            "has_dmf":       int("dimethylformamide" in solv.lower() or "dmf" in solv.lower()),
            "has_ethanol":   int("ethanol" in solv.lower()),
            "has_methanol":  int("methanol" in solv.lower()),
            "num_solvents":  solv.count(" and ") + 1 if solv and solv != "unknown" else 0,
            "has_modulator": int(mod.lower() not in ("", "unknown", "none")),
            "has_stirring":  _has_stirring(stir),
            "has_yield":     int(bool(r.get("yield_percent")) and
                                 r.get("yield_percent") != "unknown"),
            "vessel_score":  _vessel_score(ves),
            "common_metal":  _common_metal(metal),
            "common_linker": _common_linker(linker),
        })
    df = pd.DataFrame(rows)
    for col in ("temperature", "time_h", "yield_pct"):
        df[col] = df[col].fillna(df[col].median())
    return df


def labels_binary(records: List[Dict],
                  pos_labels: Tuple[str, ...] = ("P", "P_s", "P_a")) -> np.ndarray:
    return np.array([
        1 if (r["label"] in pos_labels or r.get("original_label", "") in pos_labels)
        else 0
        for r in records
    ])


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def gold_metrics(y_true: np.ndarray,
                 y_pred: np.ndarray,
                 y_prob: Optional[np.ndarray] = None) -> Dict:
    res = {
        "Bal. Acc.": balanced_accuracy_score(y_true, y_pred),
        "F1":        f1_score(y_true, y_pred, zero_division=0),
        "MCC":       matthews_corrcoef(y_true, y_pred),
    }
    if y_prob is not None:
        try:
            res["ROC-AUC"] = roc_auc_score(y_true, y_prob)
        except ValueError:
            res["ROC-AUC"] = np.nan
        res["Brier"] = brier_score_loss(y_true, y_prob)
    return res


def deploy_metrics(y_true: np.ndarray,
                   y_prob: np.ndarray,
                   group_ids: Optional[List[str]] = None) -> Dict:
    res: Dict = {}
    try:
        res["ROC-AUC"] = roc_auc_score(y_true, y_prob)
    except ValueError:
        res["ROC-AUC"] = np.nan
    try:
        res["AP"] = average_precision_score(y_true, y_prob)
    except ValueError:
        res["AP"] = np.nan

    order = np.argsort(-y_prob)
    for k in (10, 25, 50):
        res[f"P@{k}"] = float(y_true[order[:k]].sum()) / k if k <= len(order) else np.nan

    if group_ids is not None:
        group_scores: Dict[str, List] = {}
        for i, gid in enumerate(group_ids):
            group_scores.setdefault(gid, []).append((y_prob[i], y_true[i]))
        valid = [g for g, pairs in group_scores.items()
                 if 0 < sum(p[1] for p in pairs) < len(pairs)]
        if valid:
            hits1 = hits3 = 0
            for gid in valid:
                pairs = sorted(group_scores[gid], key=lambda x: -x[0])
                if pairs[0][1] == 1:
                    hits1 += 1
                if any(p[1] == 1 for p in pairs[:3]):
                    hits3 += 1
            res["Top-1 HR"] = hits1 / len(valid)
            res["Top-3 HR"] = hits3 / len(valid)

    return res


def bootstrap_ci(y_true: np.ndarray,
                 y_pred: np.ndarray,
                 n_boot: int = 1000) -> Dict:
    bas, f1s = [], []
    rng = np.random.RandomState(42)
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.choice(n, n, replace=True)
        bas.append(balanced_accuracy_score(y_true[idx], y_pred[idx]))
        f1s.append(f1_score(y_true[idx], y_pred[idx], zero_division=0))
    return {
        "BA_CI": f"[{np.percentile(bas, 2.5):.1%}, {np.percentile(bas, 97.5):.1%}]",
        "F1_CI": f"[{np.percentile(f1s, 2.5):.1%}, {np.percentile(f1s, 97.5):.1%}]",
    }


# ---------------------------------------------------------------------------
# Group A — Statistical baselines
# ---------------------------------------------------------------------------

class _RandomBaseline:
    name = "Random"

    def fit(self, X, y):
        pass

    def predict(self, X):
        return np.random.binomial(1, 0.5, len(X))

    def predict_proba(self, X):
        p = np.random.uniform(0, 1, len(X))
        return np.column_stack([1 - p, p])


class _StratifiedBaseline:
    name = "Stratified random"

    def __init__(self):
        self.pos_rate = 0.5

    def fit(self, X, y):
        self.pos_rate = y.mean()

    def predict(self, X):
        return np.random.binomial(1, self.pos_rate, len(X))

    def predict_proba(self, X):
        p = np.random.uniform(0, 1, len(X))
        return np.column_stack([1 - p, p])


class _MajorityBaseline:
    name = "Majority class"

    def __init__(self):
        self.majority = 0

    def fit(self, X, y):
        self.majority = Counter(y).most_common(1)[0][0]

    def predict(self, X):
        return np.full(len(X), self.majority)

    def predict_proba(self, X):
        p = float(self.majority)
        return np.column_stack([np.full(len(X), 1 - p), np.full(len(X), p)])


def _run_statistical(
        X_train, y_train,
        X_test_gold, y_test_gold,
        X_test_deploy, y_test_deploy,
        deploy_group_ids: List[str],
        n_avg: int = 100
        ) -> Tuple[List, List]:
    """ Evaluate statistical baselines (Groups A), averaged over `n_avg` seeds."""
    gold_rows, deploy_rows = [], []

    for ModelClass in [_RandomBaseline, _StratifiedBaseline]:
        gold_bas, gold_f1s, gold_mccs, gold_aucs = [], [], [], []
        dep_aucs, dep_aps, dep_p10s = [], [], []

        for seed in range(n_avg):
            np.random.seed(seed)
            mdl = ModelClass()
            mdl.fit(X_train, y_train)

            yp = mdl.predict(X_test_gold)
            pp = mdl.predict_proba(X_test_gold)[:, 1]
            gold_bas.append(balanced_accuracy_score(y_test_gold, yp))
            gold_f1s.append(f1_score(y_test_gold, yp, zero_division=0))
            gold_mccs.append(matthews_corrcoef(y_test_gold, yp))
            try:
                gold_aucs.append(roc_auc_score(y_test_gold, pp))
            except ValueError:
                gold_aucs.append(0.5)

            pp_d = mdl.predict_proba(X_test_deploy)[:, 1]
            try:
                dep_aucs.append(roc_auc_score(y_test_deploy, pp_d))
            except ValueError:
                dep_aucs.append(0.5)
            try:
                dep_aps.append(average_precision_score(y_test_deploy, pp_d))
            except ValueError:
                dep_aps.append(0.0)
            order = np.argsort(-pp_d)
            dep_p10s.append(float(y_test_deploy[order[:10]].sum()) / 10)

        gold_rows.append(
            {
                "Model": ModelClass.name,
                "Bal. Acc.": np.mean(gold_bas),
                "F1": np.mean(gold_f1s),
                "MCC": np.mean(gold_mccs),
                "ROC-AUC": np.mean(gold_aucs)
            }
        )
        deploy_rows.append(
            {
                "Model": ModelClass.name,
                "ROC-AUC": np.mean(dep_aucs),
                "AP": np.mean(dep_aps),
                "P@10": np.mean(dep_p10s)
            }
        )

    # Majority class (deterministic)
    maj = _MajorityBaseline()
    maj.fit(X_train, y_train)

    yp = maj.predict(X_test_gold)
    pp = maj.predict_proba(X_test_gold)[:, 1]
    gm = gold_metrics(y_test_gold, yp, pp)
    gold_rows.append(
        {
            "Model": "Majority class",
            **{k: gm[k] for k in ("Bal. Acc.", "F1", "MCC", "ROC-AUC")}
            }
    )

    pp_d = maj.predict_proba(X_test_deploy)[:, 1]
    dm = deploy_metrics(y_test_deploy, pp_d, deploy_group_ids)
    deploy_rows.append(
        {
            "Model": "Majority class",
            "ROC-AUC": dm.get("ROC-AUC", np.nan),
            "AP": dm.get("AP", np.nan),
            "P@10": dm.get("P@10", np.nan)
            }
    )

    return gold_rows, deploy_rows


# ---------------------------------------------------------------------------
# Group B — Rule-based baselines
# ---------------------------------------------------------------------------

class _WaterHeuristic:
    """Predict P iff solvent contains water."""
    name = "Rule: water solvent"

    def predict(self, records: List[Dict]) -> np.ndarray:
        return np.array(
            [1 if _has_water(r.get("solvent", "")) else 0 
                for r in records])

    def predict_proba(self, records: List[Dict]) -> np.ndarray:
        preds = self.predict(records)
        probs = np.where(preds == 1, 0.7, 0.3)
        return np.column_stack([1 - probs, probs])


class _CompositeHeuristic:
    """
    Weighted score across six domain features:
      · Water or benign solvent  (+2)
      · Temperature ≤ 120 °C     (+1)
      · Reaction time ≤ 24 h     (+1)
      · Stirring present          (+1)
      · Common scalable metal     (+1)
      · Common scalable linker    (+1)
      · No modulator              (+0.5)
    Threshold: score ≥ 3.5 → P
    """
    name = "Rule: composite heuristic"
    _threshold = 3.5
    _max_score = 7.5

    def _score(self, r: Dict) -> float:
        s = 0.0
        if _has_water(r.get("solvent", "")):
            s += 2
        t = _parse_num(r.get("temperature", ""))
        if not np.isnan(t) and t <= 120:
            s += 1
        h = _parse_num(r.get("time", ""))
        if not np.isnan(h) and h <= 24:
            s += 1
        if _has_stirring(r.get("stirring", "")):
            s += 1
        if _common_metal(r.get("metal", "")):
            s += 1
        if _common_linker(r.get("linker", "")):
            s += 1
        mod = r.get("modulator", "") or ""
        if mod.lower() in ("", "unknown", "none"):
            s += 0.5
        return s

    def predict(self, records: List[Dict]) -> np.ndarray:
        return np.array(
            [1 if self._score(r) >= self._threshold else 0 
                for r in records])

    def predict_proba(self, records: List[Dict]) -> np.ndarray:
        scores = np.array([self._score(r) for r in records])
        probs = np.clip(scores / self._max_score, 0.01, 0.99)
        return np.column_stack([1 - probs, probs])


def _run_rule_based(
        test_gold, y_test_gold,
        test_deploy, y_test_deploy,
        deploy_group_ids: List[str]
        ) -> Tuple[List, List]:
    gold_rows, deploy_rows = [], []
    for RuleClass in [_WaterHeuristic, _CompositeHeuristic]:
        mdl = RuleClass()

        yp = mdl.predict(test_gold)
        pp = mdl.predict_proba(test_gold)[:, 1]
        gm = gold_metrics(y_test_gold, yp, pp)
        gold_rows.append({"Model": RuleClass.name,
                          **{k: gm[k] for k in ("Bal. Acc.", "F1", "MCC", "ROC-AUC")}})

        pp_d = mdl.predict_proba(test_deploy)[:, 1]
        dm = deploy_metrics(y_test_deploy, pp_d, deploy_group_ids)
        deploy_rows.append({"Model": RuleClass.name,
                            "ROC-AUC": dm.get("ROC-AUC", np.nan),
                            "AP": dm.get("AP", np.nan),
                            "P@10": dm.get("P@10", np.nan)})

    return gold_rows, deploy_rows


# ---------------------------------------------------------------------------
# Group C — Supervised ML (engineered features → sklearn)
# ---------------------------------------------------------------------------

def _build_ml_models():
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    return [
        ("Logistic Regression",
         LogisticRegression(max_iter=500, C=0.5,
                            class_weight="balanced", random_state=42)),
        ("Random Forest",
         RandomForestClassifier(n_estimators=50, max_depth=2,
                                class_weight="balanced", random_state=42)),
        ("Gradient Boosting",
         GradientBoostingClassifier(n_estimators=50, max_depth=2,
                                    learning_rate=0.1, random_state=42)),
    ]


def _run_supervised_ml(
        X_train, y_train,
        X_test_gold, y_test_gold,
        X_test_deploy, y_test_deploy,
        deploy_group_ids: List[str]
        ) -> Tuple[List, List]:
    gold_rows, deploy_rows = [], []
    for name, clf in _build_ml_models():
        clf.fit(X_train, y_train)

        yp = clf.predict(X_test_gold)
        pp = clf.predict_proba(X_test_gold)[:, 1]
        gm = gold_metrics(y_test_gold, yp, pp)
        ci = bootstrap_ci(y_test_gold, yp)
        gold_rows.append(
            {
                "Model": name,
                **{k: gm[k] for k in ("Bal. Acc.", "F1", "MCC", "ROC-AUC")},
                **ci
                })

        pp_d = clf.predict_proba(X_test_deploy)[:, 1]
        dm = deploy_metrics(y_test_deploy, pp_d, deploy_group_ids)
        deploy_rows.append({"Model": name,
                            "ROC-AUC": dm.get("ROC-AUC", np.nan),
                            "AP": dm.get("AP", np.nan),
                            "P@10": dm.get("P@10", np.nan),
                            "Top-1 HR": dm.get("Top-1 HR", np.nan),
                            "Top-3 HR": dm.get("Top-3 HR", np.nan)})

    return gold_rows, deploy_rows


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run_classical_baselines(
        data_dir: Optional[str] = None,
        out_dir: Optional[str] = None,
        groups: str = "ABC",
        n_avg: int = 100
        ) -> None:
    """Run classical baseline evaluation.

    Args:
        data_dir: directory containing the JSONL splits produced by
                  ``mof-scaleup prepare`` (default: ``<repo_root>/out``).
        out_dir:  where to write result CSVs (default: ``<data_dir>/classical_results``).
        groups:   which groups to evaluate, any subset of "ABC".
        n_avg:    seeds to average for stochastic baselines (Group A).
    """
    base = Path(data_dir) if data_dir else _DEFAULT_DATA_DIR
    out  = Path(out_dir) if out_dir else base / "classical_results"
    out.mkdir(parents=True, exist_ok=True)

    print("Loading data...")
    train_data   = load_jsonl(base / "train_pu.jsonl")
    val_gold     = load_jsonl(base / "val_gold_pn.jsonl")
    test_gold    = load_jsonl(base / "test_gold_pn.jsonl")
    test_deploy  = load_jsonl(base / "test_deploy_pu.jsonl")

    y_train       = np.array([1 if r["label"] == "P" else 0 for r in train_data])
    y_test_gold   = np.array([1 if r["original_label"] == "P_s" else 0
                               for r in test_gold])
    y_test_deploy = np.array([1 if r["original_label"] == "P_a" else 0
                               for r in test_deploy])
    deploy_group_ids = [r["group_id"] for r in test_deploy]

    print(f"  train={len(train_data)}, test_gold={len(test_gold)}, "
          f"test_deploy={len(test_deploy)}")

    # Feature matrices for Groups A & C
    X_all = {
        "train":        featurize(train_data),
        "test_gold":    featurize(test_gold),
        "test_deploy":  featurize(test_deploy),
    }
    scaler_full = StandardScaler()
    X_train_sc      = scaler_full.fit_transform(X_all["train"])
    X_test_gold_sc  = scaler_full.transform(X_all["test_gold"])
    X_test_dep_sc   = scaler_full.transform(X_all["test_deploy"])

    scaler_ml = StandardScaler()
    X_train_ml     = scaler_ml.fit_transform(X_all["train"][_ML_COLS])
    X_test_gold_ml = scaler_ml.transform(X_all["test_gold"][_ML_COLS])
    X_test_dep_ml  = scaler_ml.transform(X_all["test_deploy"][_ML_COLS])

    all_gold: List[Dict]   = []
    all_deploy: List[Dict] = []

    # ---- Group A: statistical -----------------------------------------------
    if "A" in groups:
        print("\n--- Group A: Statistical baselines ---")
        g, d = _run_statistical(
            X_train_sc, y_train,
            X_test_gold_sc, y_test_gold,
            X_test_dep_sc, y_test_deploy,
            deploy_group_ids, n_avg=n_avg,
        )
        all_gold.extend(g)
        all_deploy.extend(d)
        for row in g:
            print(f"  {row['Model']:25s}  BA={row['Bal. Acc.']:.3f}  "
                  f"F1={row['F1']:.3f}  MCC={row['MCC']:.3f}")

    # ---- Group B: rule-based ------------------------------------------------
    if "B" in groups:
        print("\n--- Group B: Rule-based baselines ---")
        g, d = _run_rule_based(
            test_gold, y_test_gold,
            test_deploy, y_test_deploy,
            deploy_group_ids,
        )
        all_gold.extend(g)
        all_deploy.extend(d)
        for row in g:
            print(f"  {row['Model']:25s}  BA={row['Bal. Acc.']:.3f}  "
                  f"F1={row['F1']:.3f}  AUC={row['ROC-AUC']:.3f}")

    # ---- Group C: supervised ML ---------------------------------------------
    if "C" in groups:
        print("\n--- Group C: Supervised ML (engineered features) ---")
        g, d = _run_supervised_ml(
            X_train_ml, y_train,
            X_test_gold_ml, y_test_gold,
            X_test_dep_ml, y_test_deploy,
            deploy_group_ids,
        )
        all_gold.extend(g)
        all_deploy.extend(d)
        for row in g:
            print(f"  {row['Model']:25s}  BA={row['Bal. Acc.']:.3f}  "
                  f"F1={row['F1']:.3f}  AUC={row['ROC-AUC']:.3f}")

    # ---- Save ---------------------------------------------------------------
    if all_gold:
        gold_csv = out / "classical_gold_baselines.csv"
        pd.DataFrame(all_gold).to_csv(gold_csv, index=False, encoding="utf-8-sig")
        print(f"\nGold results     → {gold_csv}")

    if all_deploy:
        dep_csv = out / "classical_deploy_baselines.csv"
        pd.DataFrame(all_deploy).to_csv(dep_csv, index=False, encoding="utf-8-sig")
        print(f"Deployment results → {dep_csv}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--data-dir", default=None,
                   help=f"Directory containing JSONL splits (default: {_DEFAULT_DATA_DIR})")
    p.add_argument("--out-dir", default=None,
                   help="Output directory for CSVs (default: <data-dir>/classical_results)")
    p.add_argument("--group", default="ABC",
                   help="Which groups to run: any subset of A, B, C (default: ABC)")
    p.add_argument("--n-avg", type=int, default=100,
                   help="Seeds to average for stochastic baselines (default: 100)")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_classical_baselines(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        groups=args.group.upper(),
        n_avg=args.n_avg,
    )
