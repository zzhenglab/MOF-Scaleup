"""
run_revised_baselines.py
========================
Re-runs Groups A, B, C, and Embedding ML on the revised splits
(new N split: test_gold n=132, test_deploy n=450).

Groups covered (all local, no API calls):
  A -- Random / Stratified Random / Majority Class  (100 seeds)
  B -- Rule: water solvent / composite heuristic
  C -- Logistic Regression / Random Forest / Gradient Boosting
       (tabular 14-feature, 5 random seeds for error bars)
  E -- Embedding ML: LR / RF / GB
       (saves per-record prediction CSVs for bootstrap CI)

Outputs written to:
  out/revised_baselines/
    gold_results.csv          -- all models, gold benchmark
    deploy_results.csv        -- all models, deploy benchmark
    gold_ci.csv               -- 95% bootstrap CI per model
    deploy_ci.csv             -- 95% bootstrap CI per model
    preds/                    -- per-record (y_true, prob_P) for every model

Usage:
    python run_revised_baselines.py
    python run_revised_baselines.py --skip-embedding   # skip embedding (no cache available)
"""

from __future__ import annotations

import argparse
import json
import re
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, balanced_accuracy_score,
    f1_score, matthews_corrcoef, roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ── Paths ────────────────────────────────────────────────────────────────────
REPO    = Path(__file__).resolve().parent.parent   # Resub-MOFScale/
OUT_DIR = REPO / "out"
EMB_NPZ = OUT_DIR / "embedding_results" / "embeddings_cache.npz"


# ── Data loading ─────────────────────────────────────────────────────────────

def load_jsonl(path: Path) -> List[Dict]:
    """Parse JSONL (message format) into flat protocol dicts."""
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj  = json.loads(line)
            msgs = obj["messages"]
            user_content = msgs[1]["content"]
            label        = msgs[2]["content"]
            protocol     = json.loads(user_content)
            rec = {
                "label":          label,
                "original_label": obj.get("original_label", label),
                "group_id":       obj.get("group_id", ""),
                "user_content":   user_content,
            }
            rec.update(protocol)
            records.append(rec)
    return records


def y_train(records: List[Dict]) -> np.ndarray:
    return np.array([1 if r["label"] == "P" else 0 for r in records])

def y_gold(records: List[Dict]) -> np.ndarray:
    return np.array([1 if r["original_label"] == "P_s" else 0 for r in records])

def y_deploy(records: List[Dict]) -> np.ndarray:
    return np.array([1 if r["original_label"] == "P_a" else 0 for r in records])


# ── Tabular feature extraction (14 features) ─────────────────────────────────

def _parse_num(s) -> float:
    if not s or str(s).lower() in ("unknown", "nan", ""): return np.nan
    m = re.search(r"([\d.]+)", str(s)); return float(m.group(1)) if m else np.nan

def _vessel(s: str) -> int:
    v = s.lower()
    if any(k in v for k in ("reactor","flask","round-bottom","reflux","beaker")): return 2
    if any(k in v for k in ("autoclave","teflon","parr","steel")): return 1
    if any(k in v for k in ("vial","scintillation")): return -1
    return 0

def _metal_common(s: str) -> int:
    return 1 if any(k in s.lower() for k in
        ["zirconium","zrocl","zr(","copper","cu(","zinc","zn(",
         "aluminum","aluminium","al(","iron","fe(","fecl","chromium","cr("]) else 0

def _linker_common(s: str) -> int:
    return 1 if any(k in s.lower() for k in
        ["dicarboxylic","terephthalic","bdc","trimesic","btc",
         "2-methylimidazole","imidazole","fumaric"]) else 0

def featurize(records: List[Dict]) -> np.ndarray:
    rows = []
    for r in records:
        solv = r.get("solvent","") or ""
        mod  = r.get("modulator","") or ""
        rows.append([
            _parse_num(r.get("temperature","")),
            _parse_num(r.get("time","")),
            _parse_num(r.get("yield_percent","")),
            1 if "water" in solv.lower() else 0,
            int("dimethylformamide" in solv.lower() or "dmf" in solv.lower()),
            int("ethanol" in solv.lower()),
            int("methanol" in solv.lower()),
            solv.count(" and ")+1 if solv and solv!="unknown" else 0,
            int(mod.lower() not in ("","unknown","none")),
            1 if "stirr" in (r.get("stirring","") or "").lower() else 0,
            int(bool(r.get("yield_percent")) and r.get("yield_percent")!="unknown"),
            _vessel(r.get("vessel","") or ""),
            _metal_common(r.get("metal","") or ""),
            _linker_common(r.get("linker","") or ""),
        ])
    df = pd.DataFrame(rows, columns=[
        "temperature","time_h","yield_pct","has_water","has_dmf",
        "has_ethanol","has_methanol","num_solvents","has_modulator",
        "has_stirring","has_yield","vessel_score","common_metal","common_linker"])
    for col in ("temperature","time_h","yield_pct"):
        df[col] = df[col].fillna(df[col].median())
    return df.values


# ── Metrics ──────────────────────────────────────────────────────────────────

def gold_metrics(y_true: np.ndarray, y_prob: np.ndarray, thr: float = 0.5) -> Dict:
    y_pred = (y_prob >= thr).astype(int)
    return {
        "Bal.Acc": round(balanced_accuracy_score(y_true, y_pred)*100, 1),
        "F1":      round(f1_score(y_true, y_pred, zero_division=0)*100, 1),
        "MCC":     round(matthews_corrcoef(y_true, y_pred)*100, 1),
        "AUC":     round(roc_auc_score(y_true, y_prob)*100, 1),
    }

def deploy_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict:
    order = np.argsort(-y_prob)
    p10   = float(y_true[order[:10]].mean())*100 if len(order)>=10 else float("nan")
    return {
        "AUC":  round(roc_auc_score(y_true, y_prob)*100, 1),
        "AP":   round(average_precision_score(y_true, y_prob)*100, 1),
        "P@10": round(p10, 1),
    }

def bootstrap_ba_ci(y_true, y_prob, n=1000, seed=7):
    rng = np.random.default_rng(seed); pred=(y_prob>=0.5).astype(int); vals=[]; ns=len(y_true)
    for _ in range(n):
        idx=rng.choice(ns,ns,replace=True); yt,yp=y_true[idx],pred[idx]
        if len(np.unique(yt))<2: continue
        vals.append(np.mean([np.mean(yp[yt==c]==c) for c in np.unique(yt)]))
    if len(vals)<10: return float("nan"), 2.0, 2.0
    v=np.array(vals)*100; m=float(np.mean(v))
    return m, m-float(np.percentile(v,2.5)), float(np.percentile(v,97.5))-m

def bootstrap_ap_ci(y_true, y_prob, n=1000, seed=7):
    rng=np.random.default_rng(seed); vals=[]; ns=len(y_true)
    for _ in range(n):
        idx=rng.choice(ns,ns,replace=True); yt,yp=y_true[idx],y_prob[idx]
        if yt.sum()==0 or yt.sum()==ns: continue
        try: vals.append(average_precision_score(yt,yp))
        except: pass
    if len(vals)<10: return float("nan"), 2.0, 2.0
    v=np.array(vals)*100; m=float(np.mean(v))
    return m, m-float(np.percentile(v,2.5)), float(np.percentile(v,97.5))-m


# ── Composite heuristic score (Group B) ──────────────────────────────────────

def composite_score(r: Dict) -> float:
    score = 0.0
    solv  = (r.get("solvent","") or "").lower()
    metal = (r.get("metal","") or "").lower()
    link  = (r.get("linker","") or "").lower()
    mod   = (r.get("modulator","") or "").lower()
    if "water" in solv or any(k in solv for k in ("ethanol","methanol","acetonitrile")): score += 2
    temp = _parse_num(r.get("temperature",""))
    if not np.isnan(temp) and temp <= 120: score += 1
    time_ = _parse_num(r.get("time",""))
    if not np.isnan(time_) and time_ <= 24: score += 1
    if "stirr" in (r.get("stirring","") or "").lower(): score += 1
    if _metal_common(metal): score += 1
    if _linker_common(link): score += 1
    if mod in ("","unknown","none"): score += 0.5
    return float(np.clip(score / 7.5, 0.01, 0.99))


# ── Main run ─────────────────────────────────────────────────────────────────

def run(skip_embedding: bool = False) -> None:
    out = OUT_DIR / "revised_baselines"
    preds_dir = out / "preds"
    out.mkdir(parents=True, exist_ok=True)
    preds_dir.mkdir(parents=True, exist_ok=True)

    print("Loading data...")
    train_recs  = load_jsonl(OUT_DIR / "train_pu.jsonl")
    tg_recs     = load_jsonl(OUT_DIR / "test_gold_pn.jsonl")
    td_recs     = load_jsonl(OUT_DIR / "test_deploy_pu.jsonl")

    yt = y_train(train_recs)
    yg = y_gold(tg_recs)
    yd = y_deploy(td_recs)
    p_rate = float(yt.mean())
    print(f"  train pos={yt.sum()}/{len(yt)}, gold pos={yg.sum()}/{len(yg)}, deploy pos={yd.sum()}/{len(yd)}")

    gold_rows, deploy_rows = [], []
    ci_gold_rows, ci_dep_rows = [], []

    def record(name, pg, pd_):
        gm = gold_metrics(yg, pg);    dm = deploy_metrics(yd, pd_)
        gold_rows.append({"model": name, **gm})
        deploy_rows.append({"model": name, **dm})
        bg = bootstrap_ba_ci(yg, pg); bd = bootstrap_ap_ci(yd, pd_)
        ci_gold_rows.append({"model": name, "BA": bg[0],
                              "CI_lo": bg[0]-bg[1], "CI_hi": bg[0]+bg[2]})
        ci_dep_rows.append({"model": name,  "AP": bd[0],
                             "CI_lo": bd[0]-bd[1], "CI_hi": bd[0]+bd[2]})
        pd.DataFrame({"y_true": yg, "prob_P": pg}).to_csv(
            preds_dir / f"gold_{name.replace(' ','_').replace(':','').replace('/','_')}.csv", index=False)
        pd.DataFrame({"y_true": yd, "prob_P": pd_}).to_csv(
            preds_dir / f"deploy_{name.replace(' ','_').replace(':','').replace('/','_')}.csv", index=False)
        print(f"  {name:<35s} gold BA={gm['Bal.Acc']:.1f}%  deploy AP={dm['AP']:.1f}%")

    # ── Group A: Statistical ──────────────────────────────────────────────
    print("\n[Group A] Statistical baselines (100 seeds)...")
    N_SEEDS = 100
    rng_a   = np.random.default_rng(0)

    rands = [rng_a.binomial(1, 0.5, len(yg)).astype(float) for _ in range(N_SEEDS)]
    record("Random", np.mean(rands, axis=0), np.mean(
        [rng_a.binomial(1, 0.5, len(yd)).astype(float) for _ in range(N_SEEDS)], axis=0))

    strats_g = [rng_a.binomial(1, p_rate, len(yg)).astype(float) for _ in range(N_SEEDS)]
    strats_d = [rng_a.binomial(1, p_rate, len(yd)).astype(float) for _ in range(N_SEEDS)]
    record("Stratified Random", np.mean(strats_g, axis=0), np.mean(strats_d, axis=0))

    maj_g = np.full(len(yg), 1.0 if p_rate > 0.5 else 0.0)
    maj_d = np.full(len(yd), 1.0 if p_rate > 0.5 else 0.0)
    record("Majority Class", maj_g, maj_d)

    # ── Group B: Rule-based ──────────────────────────────────────────────
    print("\n[Group B] Rule-based baselines...")
    water_g = np.array([0.7 if "water" in (r.get("solvent","") or "").lower() else 0.3 for r in tg_recs])
    water_d = np.array([0.7 if "water" in (r.get("solvent","") or "").lower() else 0.3 for r in td_recs])
    record("Rule: water solvent", water_g, water_d)

    comp_g = np.array([composite_score(r) for r in tg_recs])
    comp_d = np.array([composite_score(r) for r in td_recs])
    record("Rule: composite heuristic", comp_g, comp_d)

    # ── Group C: Supervised tabular ML ───────────────────────────────────
    # CONTROLLED: identical hyperparameters and feature set to run_classical_baselines.py
    # Only the train/test JSONL files change (revised N split).
    # Original: 4 selected features, single seed=42, exact hyperparameters below.
    # Here: same hyperparameters, 5 seeds for bootstrap-compatible CI.
    print("\n[Group C] Tabular ML (4 features, original hyperparams, 5 seeds)...")
    Ft_tr_full = featurize(train_recs); Ft_g_full = featurize(tg_recs); Ft_d_full = featurize(td_recs)
    # Exact 4 features from _ML_COLS in run_classical_baselines.py
    ML_COLS = ["temperature", "num_solvents", "has_modulator", "common_metal"]
    COL_IDX = [0, 7, 8, 12]   # indices in featurize() output: temperature=0, num_solvents=7, has_modulator=8, common_metal=12
    Ft_tr = Ft_tr_full[:, COL_IDX]; Ft_g = Ft_g_full[:, COL_IDX]; Ft_d = Ft_d_full[:, COL_IDX]

    ML_MODELS = {
        # Exact hyperparameters from run_classical_baselines.py lines 484-491
        "LR (Tabular)": lambda s: LogisticRegression(
            max_iter=500, C=0.5, class_weight="balanced", random_state=s),
        "RF (Tabular)": lambda s: RandomForestClassifier(
            n_estimators=50, max_depth=2, class_weight="balanced", random_state=s),
        "GB (Tabular)": lambda s: GradientBoostingClassifier(
            n_estimators=50, max_depth=2, learning_rate=0.1, random_state=s),
    }
    SEEDS = [42, 43, 44, 45, 46]   # 5 seeds; original used single seed=42

    for name, clf_fn in ML_MODELS.items():
        all_pg, all_pd = [], []
        for seed in SEEDS:
            sc = StandardScaler()
            Xtr = sc.fit_transform(Ft_tr); Xg = sc.transform(Ft_g); Xd = sc.transform(Ft_d)
            clf = clf_fn(seed); clf.fit(Xtr, yt)
            all_pg.append(clf.predict_proba(Xg)[:, 1])
            all_pd.append(clf.predict_proba(Xd)[:, 1])
        record(name, np.mean(all_pg, axis=0), np.mean(all_pd, axis=0))

    # ── Embedding ML (load cache) ─────────────────────────────────────────
    if skip_embedding:
        print("\n[Embedding ML] Skipped (--skip-embedding).")
    elif not EMB_NPZ.exists():
        print(f"\n[Embedding ML] Cache not found at {EMB_NPZ}. Run run_embedding_baselines.py first.")
    else:
        print("\n[Embedding ML] Loading embeddings from cache...")
        cache  = np.load(EMB_NPZ, allow_pickle=True)
        sc_emb = StandardScaler(with_mean=False)
        Xe_tr  = sc_emb.fit_transform(cache["emb_train"].astype(np.float32))
        Xe_g   = sc_emb.transform(cache["emb_test_gold"].astype(np.float32))
        Xe_d   = sc_emb.transform(cache["emb_test_deploy"].astype(np.float32))

        EMB_MODELS = {
            "LR (Embedding)": LogisticRegression(max_iter=1000, C=1.0, solver="saga"),
            "RF (Embedding)": RandomForestClassifier(n_estimators=300, random_state=42),
            "GB (Embedding)": GradientBoostingClassifier(
                n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, random_state=42),
        }

        # For embedding ML, use y_train from the ORIGINAL train JSONL
        # (labels are in assistant message, same set as tabular)
        for emb_name, clf in EMB_MODELS.items():
            print(f"  Fitting {emb_name}...")
            clf.fit(Xe_tr, yt)
            pg = clf.predict_proba(Xe_g)[:, 1]
            pd_ = clf.predict_proba(Xe_d)[:, 1]
            record(emb_name, pg, pd_)

    # ── Save results ──────────────────────────────────────────────────────
    gold_df  = pd.DataFrame(gold_rows).set_index("model")
    dep_df   = pd.DataFrame(deploy_rows).set_index("model")
    ci_g_df  = pd.DataFrame(ci_gold_rows).set_index("model")
    ci_d_df  = pd.DataFrame(ci_dep_rows).set_index("model")

    gold_df.to_csv(out / "gold_results.csv")
    dep_df.to_csv(out / "deploy_results.csv")
    ci_g_df.to_csv(out / "gold_ci.csv")
    ci_d_df.to_csv(out / "deploy_ci.csv")

    print(f"\nSaved to {out}/")
    print("\n=== GOLD (Balanced Accuracy) ===")
    print(gold_df[["Bal.Acc","F1","MCC","AUC"]].to_string())
    print("\n=== DEPLOY (AP) ===")
    print(dep_df[["AUC","AP","P@10"]].to_string())


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Re-run baselines on revised splits.")
    p.add_argument("--skip-embedding", action="store_true",
                   help="Skip embedding ML (use if cache not available)")
    args = p.parse_args()
    run(skip_embedding=args.skip_embedding)
