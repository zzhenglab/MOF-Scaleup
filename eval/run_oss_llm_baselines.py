"""Open-source LLM zero-shot baselines for ScaleMOF scalability prediction.

Covers locally-deployed open-source models evaluated in the comparison table:

  · LLaMA-3-8B (meta-llama/Meta-Llama-3-8B-Instruct)

Models are evaluated zero-shot (no fine-tuning, no few-shot examples) using
the same system + user prompt as the fine-tuned model of ScaleMOF .
Soft probabilities come from the next-token logits over {P, U}.

NOTE on DeepSeek-V3.2:
  Recommend running via the cloud API (api.deepseek.com, model: deepseek-chat) see `run_baselines.py`.
  DeepSeek-V3 at 685B parameters requires ~320 GB VRAM to run locally.
  To reproduce those numbers use run_baselines.py with --models deepseek-chat
  and --deepseek-api-key (see that script for details).

Requirements::

    pip install torch transformers accelerate bitsandbytes pandas numpy

Usage (from anywhere — paths are resolved relative to this file)::

    python eval/run_oss_llm_baselines.py
    python eval/run_oss_llm_baselines.py --load-in-4bit  # 4-bit quantised

Two benchmarks:
  · Gold   (P_s vs N,  n = 73)  — classification metrics
  · Deploy (P_a vs U,  n = 367) — ranking / retrieval metrics
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)

warnings.filterwarnings("ignore")

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_DATA_DIR = _REPO_ROOT / "out"

from load_eval_data import load_jsonl

# HuggingFace imports are deferred to runtime so the module can still be
# imported on machines without GPU / transformers installed.

# ---------------------------------------------------------------------------
# Available models (local HuggingFace inference)
# ---------------------------------------------------------------------------

_MODEL_IDS: Dict[str, str] = {
    "llama": "meta-llama/Meta-Llama-3-8B-Instruct",
    # DeepSeek-V3 (685B) is not listed here because local inference requires
    # ~320 GB VRAM.  Use run_baselines.py --models deepseek-chat instead.
}

_SYSTEM_PROMPT = (
    "You are an expert in metal-organic framework synthesis and process "
    "scale-up assessment.\n"
    "You will receive a JSON object that contains only reagents and conditions.\n"
    "Your task is to determine whether the protocol shows clear potential for "
    "scale-up to gram-scale or larger production.\n"
    "P = positive or possible\n"
    "U = unknown or unlikely\n"
    "Output exactly one uppercase character with no spaces: P or U"
)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def gold_metrics(y_true, y_pred, y_prob=None) -> Dict:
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
    return res


def deploy_metrics(y_true, y_prob, group_ids=None) -> Dict:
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
    return res


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def _load_model(model_id: str, load_in_4bit: bool = False):
    """Load a causal LM and its tokenizer from HuggingFace Hub."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    print(f"Loading {model_id} …")
    kwargs: Dict = {
        "device_map": "auto",
        "trust_remote_code": True,
    }
    if load_in_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
    else:
        kwargs["torch_dtype"] = torch.float16

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model     = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    model.eval()
    return model, tokenizer


def _classify_record(model, tokenizer, rec: Dict) -> Tuple[int, float]:
    """Return (binary_pred, prob_P) for one record.

    Uses greedy decoding (temperature=0) and extracts the next-token
    probability over the {P, U} vocabulary to form a soft score.
    """
    import torch

    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user",   "content": rec["user_content"]},
    ]

    if hasattr(tokenizer, "apply_chat_template"):
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    else:
        prompt = (f"System: {_SYSTEM_PROMPT}\n\n"
                  f"User: {rec['user_content']}\n\nAssistant:")

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=2,
            do_sample=False,
            return_dict_in_generate=True,
            output_scores=True,
        )

    # First generated token text
    gen_ids  = outputs.sequences[0, inputs.input_ids.shape[1]:]
    gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

    # Soft probability from next-token logits
    scores  = outputs.scores[0]                            # (1, vocab)
    probs   = torch.softmax(scores, dim=-1)
    p_id = tokenizer.encode("P", add_special_tokens=False)[0]
    u_id = tokenizer.encode("U", add_special_tokens=False)[0]
    prob_p = probs[0, p_id].item()
    prob_u = probs[0, u_id].item()
    total  = prob_p + prob_u
    norm_p = prob_p / total if total > 0 else 0.5

    pred = 1 if gen_text.upper().startswith("P") else 0
    return pred, norm_p


def _run_model(model_hf_id: str, records: List[Dict],
               load_in_4bit: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """Run zero-shot inference for all records; return (y_pred, y_prob)."""
    model, tokenizer = _load_model(model_hf_id, load_in_4bit)

    preds, probs = [], []
    for i, rec in enumerate(records):
        pred, prob_p = _classify_record(model, tokenizer, rec)
        preds.append(pred)
        probs.append(prob_p)
        if (i + 1) % 20 == 0:
            print(f"    [{i+1}/{len(records)}]")

    return np.array(preds), np.array(probs)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run_oss_llm_baselines(data_dir: Optional[str] = None,
                           out_dir: Optional[str] = None,
                           model: str = "llama",
                           load_in_4bit: bool = False) -> None:
    """Run locally-deployed open-source LLM zero-shot baseline evaluation.

    Args:
        data_dir:      directory containing the JSONL splits
                       (default: ``<repo_root>/out``).
        out_dir:       where to write result CSVs
                       (default: ``<data_dir>/oss_llm_results``).
        model:         which model(s) to run (currently only "llama").
        load_in_4bit:  quantise to 4-bit (requires bitsandbytes; reduces VRAM).
    """
    try:
        import torch
    except ImportError:
        print("ERROR: PyTorch is required.  pip install torch")
        sys.exit(1)

    base = Path(data_dir) if data_dir else _DEFAULT_DATA_DIR
    out  = Path(out_dir) if out_dir else base / "oss_llm_results"
    out.mkdir(parents=True, exist_ok=True)

    # Select which models to run
    selected: Dict[str, str] = {}
    if model in ("all", "llama"):
        selected = _MODEL_IDS.copy()
    elif model in _MODEL_IDS:
        selected = {model: _MODEL_IDS[model]}
    else:
        print(f"Unknown model '{model}'. Available: {list(_MODEL_IDS)}")
        print("  For DeepSeek, use run_baselines.py --models deepseek-chat")
        sys.exit(1)

    # Load data
    print("Loading data...")
    test_gold    = load_jsonl(base / "test_gold_pn.jsonl")
    test_deploy  = load_jsonl(base / "test_deploy_pu.jsonl")

    y_test_gold   = np.array([1 if r["original_label"] == "P_s" else 0
                               for r in test_gold])
    y_test_deploy = np.array([1 if r["original_label"] == "P_a" else 0
                               for r in test_deploy])
    deploy_group_ids = [r["group_id"] for r in test_deploy]

    gold_rows: List[Dict]   = []
    deploy_rows: List[Dict] = []

    for key, hf_id in selected.items():
        label = hf_id.split("/")[-1]
        print(f"\n{'='*60}")
        print(f"  Model: {label}")
        print(f"{'='*60}")

        # ---- Gold benchmark ------------------------------------------------
        print("  Running on gold test set...")
        try:
            y_pred, y_prob = _run_model(hf_id, test_gold, load_in_4bit)
            gm = gold_metrics(y_test_gold, y_pred, y_prob)
            print(f"  Gold: BA={gm['Bal. Acc.']:.3f}  F1={gm['F1']:.3f}  "
                  f"MCC={gm['MCC']:.3f}  AUC={gm['ROC-AUC']:.3f}")
            gold_rows.append({"Model": f"{label} (zero-shot)", **gm})
        except Exception as exc:
            print(f"  FAILED (gold): {exc}")

        # ---- Deployment benchmark ------------------------------------------
        print("  Running on deploy test set...")
        try:
            y_pred_d, y_prob_d = _run_model(hf_id, test_deploy, load_in_4bit)
            dm = deploy_metrics(y_test_deploy, y_prob_d, deploy_group_ids)
            print(f"  Deploy: AUC={dm['ROC-AUC']:.3f}  AP={dm['AP']:.3f}  "
                  f"P@10={dm.get('P@10', float('nan')):.3f}")
            deploy_rows.append({"Model": f"{label} (zero-shot)", **dm})
        except Exception as exc:
            print(f"  FAILED (deploy): {exc}")

    # ---- Save ---------------------------------------------------------------
    if gold_rows:
        gold_csv = out / "oss_llm_gold_baselines.csv"
        pd.DataFrame(gold_rows).to_csv(gold_csv, index=False, encoding="utf-8-sig")
        print(f"\nGold results       → {gold_csv}")
    if deploy_rows:
        dep_csv = out / "oss_llm_deploy_baselines.csv"
        pd.DataFrame(deploy_rows).to_csv(dep_csv, index=False, encoding="utf-8-sig")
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
                   help="Output directory for CSVs (default: <data-dir>/oss_llm_results)")
    p.add_argument("--model", default="llama",
                   choices=list(_MODEL_IDS) + ["all"],
                   help="Which model to run (default: llama)")
    p.add_argument("--load-in-4bit", action="store_true",
                   help="Load model in 4-bit quantisation (requires bitsandbytes)")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_oss_llm_baselines(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        model=args.model,
        load_in_4bit=args.load_in_4bit,
    )
