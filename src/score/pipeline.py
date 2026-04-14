"""Step 7 — Calibrated Scoring.

``ScoringPipeline`` encapsulates PU correction, Platt scaling, and threshold
selection into a fit-once / transform-many interface.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .metrics import (
    bootstrap_gold_metrics,
    choose_threshold,
    deploy_metrics_by_file,
    deploy_metrics_pooled,
    gold_metrics,
    y_true_gold,
)


class ScoringPipeline:
    """Fit-once, transform-many scoring pipeline for PU model outputs.

    Usage::

        pipe = ScoringPipeline(use_platt=True)
        pipe.fit(val_gold_df)           # estimate c_hat, fit Platt, pick threshold
        test_gold_df = pipe.transform(test_gold_df)
        metrics = pipe.gold_metrics(test_gold_df)

    All DataFrames must contain a ``prob_P`` column (raw model output) and
    an ``original_label`` column (P_s / P_a / U / N).
    """

    def __init__(
        self,
        use_platt: bool = True,
        bootstrap_n: int = 1000,
        seed: int = 7,
    ) -> None:
        self.use_platt = use_platt
        self.bootstrap_n = bootstrap_n
        self.seed = seed

        self.c_hat: float = 0.5
        self.threshold: float = 0.5
        self._platt: Optional[LogisticRegression] = None
        self._fitted = False

    # ------------------------------------------------------------------
    def fit(self, val_gold_df: pd.DataFrame) -> "ScoringPipeline":
        """Fit on the *validation gold* split (P_s vs N)."""
        pos = val_gold_df[
            (val_gold_df["original_label"] == "P_s") & val_gold_df["prob_P"].notna()
        ]
        if len(pos) == 0:
            raise ValueError("No P_s rows with valid prob_P in val_gold_df.")
        self.c_hat = float(np.clip(pos["prob_P"].mean(), 1e-6, 0.999))

        vg = self._add_pu(val_gold_df)

        if self.use_platt:
            fit_df = vg.dropna(subset=["pu_score"]).copy()
            y_fit = y_true_gold(fit_df)
            x_fit = fit_df["pu_score"].clip(1e-6, 1 - 1e-6).to_numpy().reshape(-1, 1)
            if len(np.unique(y_fit)) == 2 and len(fit_df) >= 10:
                self._platt = LogisticRegression(solver="lbfgs")
                self._platt.fit(x_fit, y_fit)

        vg = self._add_final_score(vg)

        sub = vg.dropna(subset=["final_score"])
        if len(sub) > 0:
            self.threshold, _ = choose_threshold(
                y_true_gold(sub), sub["final_score"].to_numpy(dtype=float)
            )

        self._fitted = True
        return self

    # ------------------------------------------------------------------
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add ``raw_q``, ``pu_score``, and ``final_score`` columns."""
        if not self._fitted:
            raise RuntimeError("Call fit() before transform().")
        out = self._add_pu(df)
        return self._add_final_score(out)

    # ------------------------------------------------------------------
    def gold_metrics(self, df: pd.DataFrame) -> Dict[str, Any]:
        return gold_metrics(df, "final_score", self.threshold)

    def deploy_metrics(self, df: pd.DataFrame) -> Dict[str, Any]:
        return deploy_metrics_pooled(df, "final_score")

    def deploy_file_metrics(self, df: pd.DataFrame) -> pd.DataFrame:
        return deploy_metrics_by_file(df, "final_score")

    def bootstrap_ci(self, test_gold_df: pd.DataFrame) -> pd.DataFrame:
        boot = bootstrap_gold_metrics(
            test_gold_df, "final_score", self.threshold,
            n_boot=self.bootstrap_n, seed=self.seed,
        )
        if len(boot) == 0:
            return pd.DataFrame()
        rows = []
        for col in ["balanced_accuracy", "f1", "mcc", "roc_auc", "pr_auc"]:
            vals = boot[col].dropna().to_numpy()
            if len(vals) == 0:
                continue
            rows.append({
                "metric": col,
                "mean": float(np.mean(vals)),
                "ci_low_2.5": float(np.percentile(vals, 2.5)),
                "ci_high_97.5": float(np.percentile(vals, 97.5)),
            })
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    def _add_pu(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["raw_q"] = out["prob_P"]
        out["pu_score"] = np.where(
            out["raw_q"].notna(),
            np.clip(out["raw_q"] / self.c_hat, 0.0, 1.0),
            np.nan,
        )
        return out

    def _add_final_score(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["final_score"] = np.nan
        mask = out["pu_score"].notna()
        if not mask.any():
            return out
        if self._platt is not None:
            x = out.loc[mask, "pu_score"].clip(1e-6, 1 - 1e-6).to_numpy().reshape(-1, 1)
            out.loc[mask, "final_score"] = self._platt.predict_proba(x)[:, 1]
        else:
            out.loc[mask, "final_score"] = out.loc[mask, "pu_score"]
        return out
