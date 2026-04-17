"""Command-line interface for the MOF-Scaleup workflow.

Subcommands
-----------
  mof-scaleup extract   — Stage 1: LLM agent extracts synthesis protocols from PDFs
  mof-scaleup prepare   — Stage 2: build labels and split into JSONL files
  mof-scaleup finetune  — Stage 3: upload training file and launch fine-tuning job
  mof-scaleup score     — Stage 4: evaluate fine-tuned model; write metrics tables
  mof-scaleup run       — Run all four stages end-to-end in one command
"""

from __future__ import annotations

import argparse


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="mof-scaleup",
        description="Predicting Synthesis Scalability of Metal-Organic Frameworks",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ------------------------------------------------------------------ extract
    p_ext = sub.add_parser(
        "extract",
        help="Extract synthesis protocols from PDFs using an LLM agent",
    )
    p_ext.add_argument("pdf_dir", help="Directory containing PDF papers")
    p_ext.add_argument("--excel-out", default="mof_scaleup_extraction.xlsx")
    p_ext.add_argument("--json-out-dir", default="mof_scaleup_json")
    p_ext.add_argument(
        "--provider", default="openai", choices=["openai", "anthropic"],
        help="API provider for extraction (default: openai)",
    )
    p_ext.add_argument(
        "--model", default=None,
        help="Model ID (default: claude-opus-4-5 for anthropic, gpt-5.4 for openai)",
    )
    p_ext.add_argument("--concurrency", type=int, default=5)
    p_ext.add_argument("--flush-every", type=int, default=5)
    p_ext.add_argument("--no-skip-existing", action="store_true")
    p_ext.add_argument(
        "--prompt-version", default=None,
        help="Load extraction prompts from versioned registry (e.g. 'v1')",
    )
    p_ext.add_argument(
        "--cache-dir", default=None,
        help="Directory for JSON-file extraction cache (content-hash based)",
    )

    # ----------------------------------------------------------------- prepare
    p_prep = sub.add_parser(
        "prepare",
        help="Split dataset and prepare JSONL files for fine-tuning / evaluation",
    )
    p_prep.add_argument(
        "--data-path", default="synthesis_protocols_dataset.xlsx",
        help="Path to the master Excel dataset",
    )
    p_prep.add_argument("--out-dir", default="out")
    p_prep.add_argument("--seed", type=int, default=42)
    p_prep.add_argument("--train-frac", type=float, default=0.70)
    p_prep.add_argument("--val-frac",   type=float, default=0.15)
    p_prep.add_argument("--test-frac",  type=float, default=0.15)
    p_prep.add_argument(
        "--prompt-version", default=None,
        help="Load classification prompt from versioned registry (e.g. 'v1')",
    )

    # ---------------------------------------------------------------- finetune
    p_ft = sub.add_parser(
        "finetune",
        help="Upload training JSONL and launch a fine-tuning job on OpenAI",
    )
    p_ft.add_argument(
        "--train-file", default="out/train_pu.jsonl",
        help="Path to train_pu.jsonl produced by 'prepare'",
    )
    p_ft.add_argument("--base-model", default="gpt-4.1")
    p_ft.add_argument("--suffix", default="scale-up-score")
    p_ft.add_argument(
        "--no-poll", action="store_true",
        help="Create job but do not wait for completion",
    )
    p_ft.add_argument(
        "--job-id", default=None,
        help="Skip upload and monitor an existing job ID instead",
    )

    # ------------------------------------------------------------------- score
    p_sc = sub.add_parser(
        "score",
        help="Evaluate the fine-tuned model on gold and deployment benchmarks",
    )
    p_sc.add_argument(
        "--model-id", default=None,
        help="Fine-tuned model ID (ft:gpt-4.1-...).  Defaults to the last known ID.",
    )
    p_sc.add_argument(
        "--data-dir", default=None,
        help="Directory containing JSONL splits (default: <repo>/out)",
    )
    p_sc.add_argument("--no-platt", action="store_true", help="Skip Platt scaling")
    p_sc.add_argument("--bootstrap-n", type=int, default=1000)

    # --------------------------------------------------------------------- run
    p_run = sub.add_parser(
        "run",
        help=(
            "End-to-end pipeline: extract → prepare → finetune → score. "
            "Pass --skip-extract / --skip-prepare / --skip-finetune to resume "
            "from a later stage."
        ),
    )
    # -- extract args (optional; skip if not needed)
    p_run.add_argument(
        "--pdf-dir", default=None,
        help="PDF directory for extraction (required unless --skip-extract)",
    )
    p_run.add_argument("--excel-out", default="mof_scaleup_extraction.xlsx")
    p_run.add_argument("--json-out-dir", default="mof_scaleup_json")
    p_run.add_argument(
        "--provider", default="openai", choices=["openai", "anthropic"],
    )
    p_run.add_argument("--extract-model", default=None, dest="extract_model",
                       help="LLM model used for extraction")
    p_run.add_argument("--concurrency", type=int, default=5)
    p_run.add_argument("--flush-every", type=int, default=5)
    p_run.add_argument(
        "--cache-dir", default=None,
        help="Directory for JSON-file extraction cache",
    )
    # -- prepare args
    p_run.add_argument(
        "--data-path", default="synthesis_protocols_dataset.xlsx",
        help="Master Excel dataset (used by prepare)",
    )
    p_run.add_argument("--out-dir", default="out")
    p_run.add_argument("--seed", type=int, default=42)
    p_run.add_argument("--train-frac", type=float, default=0.70)
    p_run.add_argument("--val-frac",   type=float, default=0.15)
    p_run.add_argument("--test-frac",  type=float, default=0.15)
    # -- finetune args
    p_run.add_argument("--base-model", default="gpt-4.1")
    p_run.add_argument("--suffix", default="scale-up-score")
    # -- score args
    p_run.add_argument("--no-platt", action="store_true")
    p_run.add_argument("--bootstrap-n", type=int, default=1000)
    # -- prompt version (shared across extract + prepare)
    p_run.add_argument(
        "--prompt-version", default=None,
        help="Load prompts from versioned registry (e.g. 'v1')",
    )
    # -- skip flags
    p_run.add_argument(
        "--skip-extract", action="store_true",
        help="Skip the extraction stage (PDF → Excel/JSON already done)",
    )
    p_run.add_argument(
        "--skip-prepare", action="store_true",
        help="Skip the prepare stage (JSONL splits already exist in --out-dir)",
    )
    p_run.add_argument(
        "--skip-finetune", action="store_true",
        help="Skip fine-tuning; requires --model-id pointing to an existing ft model",
    )
    p_run.add_argument(
        "--model-id", default=None,
        help="Use this fine-tuned model ID instead of launching a new job "
             "(implies --skip-finetune)",
    )

    args = parser.parse_args(argv)
    _validate_args(args)

    # ================================================================ dispatch
    if args.command == "extract":
        _do_extract(args)

    elif args.command == "prepare":
        _do_prepare(args)

    elif args.command == "finetune":
        _do_finetune(args)

    elif args.command == "score":
        _do_score(args)

    elif args.command == "run":
        _do_run(args)


# -------------------------------------------------------------------- helpers

def _do_extract(args: argparse.Namespace) -> None:
    from .data import run_extraction
    run_extraction(
        pdf_dir=args.pdf_dir,
        excel_out=args.excel_out,
        model=args.model,
        concurrency=args.concurrency,
        flush_every=args.flush_every,
        json_out_dir=args.json_out_dir,
        skip_existing=not args.no_skip_existing,
        provider=args.provider,
        prompt_version=getattr(args, "prompt_version", None),
        cache_dir=getattr(args, "cache_dir", None),
    )


def _do_prepare(args: argparse.Namespace) -> None:
    from .curate import prepare_dataset
    prepare_dataset(
        data_path=args.data_path,
        out_dir=args.out_dir,
        seed=args.seed,
        train_frac=args.train_frac,
        val_frac=args.val_frac,
        test_frac=args.test_frac,
        prompt_version=getattr(args, "prompt_version", None),
    )


def _do_finetune(args: argparse.Namespace) -> None:
    from .train import poll_job, run_finetune
    if getattr(args, "job_id", None):
        poll_job(args.job_id)
    else:
        train_file = getattr(args, "train_file", None) or (
            f"{getattr(args, 'out_dir', 'out')}/train_pu.jsonl"
        )
        # run_finetune(poll=False) returns job_id; poll_job blocks and returns model_id
        job_id = run_finetune(
            train_file=train_file,
            base_model=args.base_model,
            suffix=args.suffix,
            poll=False,
        )
        if getattr(args, "no_poll", False):
            print(f"Job submitted: {job_id}  (--no-poll set; not waiting for completion)")
        else:
            poll_job(job_id)


def _do_score(args: argparse.Namespace) -> None:
    import warnings
    from .score import DEFAULT_MODEL_ID, run_evaluation
    model_id = getattr(args, "model_id", None) or DEFAULT_MODEL_ID
    if not getattr(args, "model_id", None):
        warnings.warn(
            f"--model-id not provided; falling back to hardcoded default "
            f"{DEFAULT_MODEL_ID!r}.  Pass --model-id explicitly to avoid "
            "silent model drift across experiments.",
            UserWarning,
            stacklevel=2,
        )
    run_evaluation(
        data_dir=getattr(args, "data_dir", None),
        model_id=model_id,
        use_platt=not args.no_platt,
        bootstrap_n=args.bootstrap_n,
    )


def _do_run(args: argparse.Namespace) -> None:
    """Chain all four stages, honouring --skip-* flags."""

    # Stage 1 — extract
    if not args.skip_extract:
        if not args.pdf_dir:
            raise SystemExit(
                "error: --pdf-dir is required for the extraction stage.  "
                "Pass --skip-extract to skip it."
            )
        from .data import run_extraction
        print("\n=== Stage 1 / 4 — Extract ===")
        run_extraction(
            pdf_dir=args.pdf_dir,
            excel_out=args.excel_out,
            model=args.extract_model,
            concurrency=args.concurrency,
            flush_every=args.flush_every,
            json_out_dir=args.json_out_dir,
            skip_existing=True,
            provider=args.provider,
            prompt_version=getattr(args, "prompt_version", None),
            cache_dir=getattr(args, "cache_dir", None),
        )
    else:
        print("=== Stage 1 / 4 — Extract  [skipped] ===")

    # Stage 2 — prepare
    if not args.skip_prepare:
        from .curate import prepare_dataset
        print("\n=== Stage 2 / 4 — Prepare ===")
        prepare_dataset(
            data_path=args.data_path,
            out_dir=args.out_dir,
            seed=args.seed,
            train_frac=args.train_frac,
            val_frac=args.val_frac,
            test_frac=args.test_frac,
            prompt_version=getattr(args, "prompt_version", None),
        )
    else:
        print("=== Stage 2 / 4 — Prepare  [skipped] ===")

    # Stage 3 — finetune
    if args.model_id:
        # User supplied a ready-made model ID — jump straight to scoring
        args.skip_finetune = True
        model_id = args.model_id
        print(f"=== Stage 3 / 4 — Finetune  [skipped; using {model_id}] ===")
    elif args.skip_finetune:
        from .score import DEFAULT_MODEL_ID
        model_id = DEFAULT_MODEL_ID
        print(f"=== Stage 3 / 4 — Finetune  [skipped; using default {model_id}] ===")
    else:
        from .train import poll_job, run_finetune
        print("\n=== Stage 3 / 4 — Finetune ===")
        train_file = f"{args.out_dir}/train_pu.jsonl"
        # run_finetune(poll=False) → job_id; poll_job blocks until done → model_id
        job_id = run_finetune(
            train_file=train_file,
            base_model=args.base_model,
            suffix=args.suffix,
            poll=False,
        )
        model_id = poll_job(job_id)
        print(f"Fine-tuned model: {model_id}")

    # Stage 4 — score
    from .score import run_evaluation
    print("\n=== Stage 4 / 4 — Score ===")
    run_evaluation(
        data_dir=args.out_dir,
        model_id=model_id,
        use_platt=not args.no_platt,
        bootstrap_n=args.bootstrap_n,
    )

    print("\n=== Pipeline complete ===")


def _validate_args(args: argparse.Namespace) -> None:
    """Fail fast with a clear message before any stage is entered."""
    import os

    cmd = args.command

    # -- split fractions: only when prepare will actually run ----------------
    prepare_will_run = cmd == "prepare" or (cmd == "run" and not getattr(args, "skip_prepare", False))
    if prepare_will_run:
        tf = getattr(args, "train_frac", 0.0)
        vf = getattr(args, "val_frac",   0.0)
        xf = getattr(args, "test_frac",  0.0)
        for flag, frac in (("--train-frac", tf), ("--val-frac", vf), ("--test-frac", xf)):
            if not (0.0 < frac < 1.0):
                raise SystemExit(f"error: {flag} must be in (0, 1), got {frac}")
        if abs(tf + vf + xf - 1.0) > 1e-6:
            raise SystemExit(
                f"error: --train-frac + --val-frac + --test-frac must sum to 1.0 "
                f"(got {tf} + {vf} + {xf} = {tf + vf + xf:.6f})"
            )

    # -- path existence -------------------------------------------------------
    if cmd == "prepare" and not os.path.exists(args.data_path):
        raise SystemExit(f"error: dataset file not found: {args.data_path}")

    if cmd == "finetune" and not getattr(args, "job_id", None):
        train_file = getattr(args, "train_file", "out/train_pu.jsonl")
        if not os.path.exists(train_file):
            raise SystemExit(f"error: training file not found: {train_file}")

    # -- lower bounds ---------------------------------------------------------
    if cmd in ("score", "run") and args.bootstrap_n < 1:
        raise SystemExit(f"error: --bootstrap-n must be >= 1, got {args.bootstrap_n}")

    # concurrency is only used by the extract stage
    extract_will_run = cmd == "extract" or (cmd == "run" and not getattr(args, "skip_extract", False))
    if extract_will_run and args.concurrency < 1:
        raise SystemExit(f"error: --concurrency must be >= 1, got {args.concurrency}")


if __name__ == "__main__":
    main()
