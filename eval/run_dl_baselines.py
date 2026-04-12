"""Deep-learning baselines for ESU-MOF scalability prediction.

Covers two neural baselines in the comparison table:

  · BiLSTM (char-level) — character embedding + bidirectional LSTM
  · BERT (fine-tuned)   — HuggingFace BERT / SciBERT, last-layer fine-tuning

Both take the linearised protocol text as input (``protocol_to_text``),
not the engineered feature matrix used by the classical baselines.
Both are trained on ``train_pu.jsonl`` with early stopping on val_gold ROC-AUC.

Requirements::

    pip install torch transformers scikit-learn pandas numpy

Usage (from anywhere — paths are resolved relative to this file)::

    python eval/run_dl_baselines.py                # both (GPU recommended)
    python eval/run_dl_baselines.py --model lstm   # BiLSTM only (CPU ~5 min)
    python eval/run_dl_baselines.py --model bert   # BERT only  (GPU strongly recommended)
    python eval/run_dl_baselines.py --bert-name allenai/scibert_scivocab_uncased

Two benchmarks:
  · Gold   (P_s vs N,  n = 73)  — classification metrics
  · Deploy (P_a vs U,  n = 367) — ranking / retrieval metrics
"""

from __future__ import annotations

import argparse
import json
import re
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
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_DATA_DIR = _REPO_ROOT / "out"

from load_eval_data import load_jsonl

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    from transformers import AutoModel, AutoTokenizer
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False


# load_jsonl imported from load_eval_data


def protocol_to_text(rec: Dict) -> str:
    """Linearise the protocol JSON into a natural-language sentence."""
    parts = []
    for key in ("metal", "linker", "modulator", "metal_linker_ratio",
                "solvent", "temperature", "time", "vessel",
                "stirring", "yield_percent"):
        val = rec.get(key, "unknown")
        if val and val != "unknown":
            parts.append(f"{key.replace('_', ' ')}: {val}")
    return "; ".join(parts)


# ---------------------------------------------------------------------------
# Metrics (shared)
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


def bootstrap_ci(y_true, y_pred, n_boot: int = 1000) -> Dict:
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


# ===========================================================================
# Baseline 1 — BiLSTM on character-level protocol text
# ===========================================================================

class _CharVocab:
    """Character-level vocabulary built from training texts."""

    def __init__(self):
        self.char2idx: Dict[str, int] = {"<pad>": 0, "<unk>": 1}

    def build(self, texts: List[str]) -> None:
        for c in sorted({ch for t in texts for ch in t}):
            if c not in self.char2idx:
                self.char2idx[c] = len(self.char2idx)

    def encode(self, text: str, max_len: int = 512) -> List[int]:
        return [self.char2idx.get(c, 1) for c in text[:max_len]]

    def __len__(self) -> int:
        return len(self.char2idx)


class _TextDataset(Dataset):
    def __init__(self, texts, labels, vocab: _CharVocab, max_len: int = 512):
        self.texts, self.labels, self.vocab, self.max_len = \
            texts, labels, vocab, max_len

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.vocab.encode(self.texts[idx], self.max_len), self.labels[idx]


def _collate_text(batch):
    ids_list, labels = zip(*batch)
    max_len = max(len(ids) for ids in ids_list)
    padded = np.zeros((len(ids_list), max_len), dtype=np.int64)
    for i, ids in enumerate(ids_list):
        padded[i, :len(ids)] = ids
    return torch.tensor(padded), torch.tensor(labels, dtype=torch.float32)


class _LSTMClassifier(nn.Module):
    """Char-embedding → BiLSTM → last hidden state → FC → logit."""

    def __init__(self, vocab_size, embed_dim=32, hidden_dim=64,
                 num_layers=1, dropout=0.5):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=num_layers,
                            batch_first=True, bidirectional=True,
                            dropout=dropout if num_layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, 1)   # ×2 for bidirectional

    def forward(self, x):
        emb = self.embedding(x)
        _, (hn, _) = self.lstm(emb)              # hn: (2*L, B, H)
        hidden = torch.cat([hn[-2], hn[-1]], dim=-1)   # (B, 2H)
        return self.fc(self.dropout(hidden)).squeeze(-1)


def _train_lstm(train_texts, y_train, val_texts, y_val,
                epochs=15, lr=1e-3, batch_size=32,
                device="cpu") -> Tuple[_LSTMClassifier, _CharVocab]:
    vocab = _CharVocab()
    vocab.build(train_texts)
    print(f"    Vocab size: {len(vocab)}")

    train_ds = _TextDataset(train_texts, y_train, vocab)
    val_ds   = _TextDataset(val_texts,   y_val,   vocab)

    counts  = np.bincount(y_train.astype(int))
    weights = 1.0 / counts[y_train.astype(int)]
    sampler = WeightedRandomSampler(weights, len(weights), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              sampler=sampler, collate_fn=_collate_text)
    val_loader   = DataLoader(val_ds, batch_size=batch_size,
                              shuffle=False, collate_fn=_collate_text)

    model     = _LSTMClassifier(len(vocab)).to(device)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([counts[0] / max(counts[1], 1)],
                                dtype=torch.float32).to(device))
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_auc, best_state = 0.0, None
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()

        model.eval()
        probs_list, labels_list = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                probs_list.append(torch.sigmoid(model(xb.to(device))).cpu().numpy())
                labels_list.append(yb.numpy())
        val_probs  = np.concatenate(probs_list)
        val_labels = np.concatenate(labels_list)
        try:
            val_auc = roc_auc_score(val_labels, val_probs)
        except ValueError:
            val_auc = 0.5

        if val_auc > best_auc:
            best_auc  = val_auc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if (epoch + 1) % 5 == 0:
            print(f"    Epoch {epoch+1:3d}/{epochs}  "
                  f"loss={total_loss/len(train_loader):.4f}  "
                  f"val_AUC={val_auc:.4f}  best={best_auc:.4f}")

    model.load_state_dict(best_state)
    return model, vocab


def _eval_lstm(model, texts, y, vocab, batch_size=32, device="cpu"):
    ds     = _TextDataset(texts, y, vocab)
    loader = DataLoader(ds, batch_size=batch_size,
                        shuffle=False, collate_fn=_collate_text)
    model.eval()
    probs_list = []
    with torch.no_grad():
        for xb, _ in loader:
            probs_list.append(torch.sigmoid(model(xb.to(device))).cpu().numpy())
    probs = np.concatenate(probs_list)
    return (probs >= 0.5).astype(int), probs


# ===========================================================================
# Baseline 2 — BERT (or SciBERT) fine-tuning
# ===========================================================================

class _BERTDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=256):
        self.texts, self.labels, self.tokenizer, self.max_len = \
            texts, labels, tokenizer, max_len

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label":          torch.tensor(self.labels[idx], dtype=torch.float32),
        }


class _BERTClassifier(nn.Module):
    """Pre-trained BERT → [CLS] → Dropout → Linear → logit."""

    def __init__(self, model_name="bert-base-uncased", dropout=0.3):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.encoder.config.hidden_size, 1)

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0, :]
        return self.classifier(self.dropout(cls)).squeeze(-1)


def _train_bert(train_texts, y_train, val_texts, y_val,
                model_name="bert-base-uncased",
                epochs=4, lr=2e-5, batch_size=16,
                device="cpu"):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = _BERTClassifier(model_name).to(device)

    # Freeze all encoder layers; unfreeze only the last transformer block
    for param in model.encoder.parameters():
        param.requires_grad = False
    for layer in model.encoder.encoder.layer[-1:]:
        for param in layer.parameters():
            param.requires_grad = True

    train_ds = _BERTDataset(train_texts, y_train, tokenizer)
    val_ds   = _BERTDataset(val_texts,   y_val,   tokenizer)

    counts  = np.bincount(y_train.astype(int))
    weights = 1.0 / counts[y_train.astype(int)]
    sampler = WeightedRandomSampler(weights, len(weights), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False)

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([counts[0] / max(counts[1], 1)],
                                dtype=torch.float32).to(device))
    optimizer = optim.AdamW([
        {"params": [p for blk in model.encoder.encoder.layer[-1:]
                    for p in blk.parameters()], "lr": lr},
        {"params": model.classifier.parameters(), "lr": lr * 10},
    ], weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    scheduler = optim.lr_scheduler.LinearLR(
        optimizer, start_factor=1.0, end_factor=0.0, total_iters=total_steps)

    best_auc, best_state = 0.0, None
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            ids   = batch["input_ids"].to(device)
            mask  = batch["attention_mask"].to(device)
            lbls  = batch["label"].to(device)
            optimizer.zero_grad()
            loss = criterion(model(ids, mask), lbls)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

        model.eval()
        probs_list, labels_list = [], []
        with torch.no_grad():
            for batch in val_loader:
                logits = model(batch["input_ids"].to(device),
                               batch["attention_mask"].to(device))
                probs_list.append(torch.sigmoid(logits).cpu().numpy())
                labels_list.append(batch["label"].numpy())
        val_probs  = np.concatenate(probs_list)
        val_labels = np.concatenate(labels_list)
        try:
            val_auc = roc_auc_score(val_labels, val_probs)
        except ValueError:
            val_auc = 0.5

        if val_auc > best_auc:
            best_auc  = val_auc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        print(f"    Epoch {epoch+1}/{epochs}  "
              f"loss={total_loss/len(train_loader):.4f}  "
              f"val_AUC={val_auc:.4f}  best={best_auc:.4f}")

    model.load_state_dict(best_state)
    return model, tokenizer


def _eval_bert(model, texts, y, tokenizer, batch_size=16, device="cpu"):
    ds     = _BERTDataset(texts, y, tokenizer)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    model.eval()
    probs_list = []
    with torch.no_grad():
        for batch in loader:
            logits = model(batch["input_ids"].to(device),
                           batch["attention_mask"].to(device))
            probs_list.append(torch.sigmoid(logits).cpu().numpy())
    probs = np.concatenate(probs_list)
    return (probs >= 0.5).astype(int), probs


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run_dl_baselines(data_dir: Optional[str] = None,
                     out_dir: Optional[str] = None,
                     model: str = "all",
                     bert_name: str = "bert-base-uncased") -> None:
    """Run deep-learning baseline evaluation.

    Args:
        data_dir:  directory containing the JSONL splits
                   (default: ``<repo_root>/out``).
        out_dir:   where to write result CSVs
                   (default: ``<data_dir>/dl_results``).
        model:     which baseline to run: "lstm", "bert", or "all".
        bert_name: HuggingFace model ID for the BERT baseline.
    """
    if not HAS_TORCH:
        print("ERROR: PyTorch is required.  pip install torch")
        sys.exit(1)

    base = Path(data_dir) if data_dir else _DEFAULT_DATA_DIR
    out  = Path(out_dir) if out_dir else base / "dl_results"
    out.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Load data
    print("Loading data...")
    train_data   = load_jsonl(base / "train_pu.jsonl")
    val_gold     = load_jsonl(base / "val_gold_pn.jsonl")
    test_gold    = load_jsonl(base / "test_gold_pn.jsonl")
    test_deploy  = load_jsonl(base / "test_deploy_pu.jsonl")

    y_train       = np.array([1 if r["label"] == "P" else 0 for r in train_data])
    y_val_gold    = np.array([1 if r["original_label"] == "P_s" else 0
                               for r in val_gold])
    y_test_gold   = np.array([1 if r["original_label"] == "P_s" else 0
                               for r in test_gold])
    y_test_deploy = np.array([1 if r["original_label"] == "P_a" else 0
                               for r in test_deploy])
    deploy_group_ids = [r["group_id"] for r in test_deploy]

    train_texts       = [protocol_to_text(r) for r in train_data]
    val_gold_texts    = [protocol_to_text(r) for r in val_gold]
    test_gold_texts   = [protocol_to_text(r) for r in test_gold]
    test_deploy_texts = [protocol_to_text(r) for r in test_deploy]

    gold_rows: List[Dict]   = []
    deploy_rows: List[Dict] = []

    # ---- BiLSTM (char-level) ------------------------------------------------
    if model in ("all", "lstm"):
        print("\n" + "=" * 60)
        print("  Baseline: BiLSTM (char-level)")
        print("=" * 60)
        lstm_model, vocab = _train_lstm(
            train_texts, y_train,
            val_gold_texts, y_val_gold,
            device=device,
        )

        preds, probs = _eval_lstm(lstm_model, test_gold_texts, y_test_gold,
                                  vocab, device=device)
        gm = gold_metrics(y_test_gold, preds, probs)
        ci = bootstrap_ci(y_test_gold, preds)
        print(f"\n  Gold:   BA={gm['Bal. Acc.']:.3f} {ci['BA_CI']}  "
              f"F1={gm['F1']:.3f}  MCC={gm['MCC']:.3f}  AUC={gm['ROC-AUC']:.3f}")
        gold_rows.append({"Model": "BiLSTM (char-level)", **gm, **ci})

        _, probs_d = _eval_lstm(lstm_model, test_deploy_texts, y_test_deploy,
                                vocab, device=device)
        dm = deploy_metrics(y_test_deploy, probs_d, deploy_group_ids)
        print(f"  Deploy: AUC={dm['ROC-AUC']:.3f}  AP={dm['AP']:.3f}  "
              f"P@10={dm.get('P@10', float('nan')):.3f}")
        deploy_rows.append({"Model": "BiLSTM (char-level)", **dm})

    # ---- BERT (fine-tuned) --------------------------------------------------
    if model in ("all", "bert"):
        if not HAS_TRANSFORMERS:
            print("SKIP BERT: transformers not installed.  "
                  "pip install transformers")
        else:
            print("\n" + "=" * 60)
            print(f"  Baseline: BERT fine-tuned ({bert_name})")
            print("=" * 60)
            try:
                bert_model, tokenizer = _train_bert(
                    train_texts, y_train,
                    val_gold_texts, y_val_gold,
                    model_name=bert_name,
                    device=device,
                )

                preds, probs = _eval_bert(bert_model, test_gold_texts,
                                          y_test_gold, tokenizer, device=device)
                gm = gold_metrics(y_test_gold, preds, probs)
                ci = bootstrap_ci(y_test_gold, preds)
                short = bert_name.split("/")[-1]
                print(f"\n  Gold:   BA={gm['Bal. Acc.']:.3f} {ci['BA_CI']}  "
                      f"F1={gm['F1']:.3f}  MCC={gm['MCC']:.3f}  "
                      f"AUC={gm['ROC-AUC']:.3f}")
                gold_rows.append({"Model": f"BERT ({short})", **gm, **ci})

                _, probs_d = _eval_bert(bert_model, test_deploy_texts,
                                        y_test_deploy, tokenizer, device=device)
                dm = deploy_metrics(y_test_deploy, probs_d, deploy_group_ids)
                print(f"  Deploy: AUC={dm['ROC-AUC']:.3f}  AP={dm['AP']:.3f}  "
                      f"P@10={dm.get('P@10', float('nan')):.3f}")
                deploy_rows.append({"Model": f"BERT ({short})", **dm})

            except Exception as exc:
                print(f"  BERT FAILED: {exc}")

    # ---- Save ---------------------------------------------------------------
    if gold_rows:
        gold_csv = out / "dl_gold_baselines.csv"
        pd.DataFrame(gold_rows).to_csv(gold_csv, index=False, encoding="utf-8-sig")
        print(f"\nGold results       → {gold_csv}")
    if deploy_rows:
        dep_csv = out / "dl_deploy_baselines.csv"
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
                   help="Output directory for CSVs (default: <data-dir>/dl_results)")
    p.add_argument("--model", default="all",
                   choices=["all", "lstm", "bert"],
                   help="Which DL baseline to run (default: all)")
    p.add_argument("--bert-name", default="bert-base-uncased",
                   help="HuggingFace model ID for the BERT baseline "
                        "(default: bert-base-uncased; "
                        "try allenai/scibert_scivocab_uncased)")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_dl_baselines(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        model=args.model,
        bert_name=args.bert_name,
    )
