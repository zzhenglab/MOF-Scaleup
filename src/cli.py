"""Command-line interface for the ESU-MOF workflow.

  esu-mof extract   — Stage 1: LLM agent extracts synthesis protocols from PDFs
  esu-mof prepare   — Stage 2: build labels and split into JSONL files
  esu-mof finetune  — Stage 3: upload training file and launch fine-tuning job

Stage 4 evaluation lives in eval/ and is run directly as Python scripts.
"""

from __future__ import annotations

import argparse


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="esu-mof",
        description="ESU-MOF: Predicting Synthesis Scalability of Metal-Organic Frameworks",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ---- extract ----
    p_ext = sub.add_parser(
        "extract",
        help="Extract synthesis protocols from PDFs using an LLM agent",
    )
    p_ext.add_argument("pdf_dir", help="Directory containing PDF papers")
    p_ext.add_argument("--excel-out", default="mof_scaleup_extraction.xlsx")
    p_ext.add_argument("--json-out-dir", default="mof_scaleup_json")
    p_ext.add_argument(
        "--provider", default="openai", choices=["openai", "anthropic"],
        help="API provider for extraction (default: openai / gpt-5.4, matching notebook)",
    )
    p_ext.add_argument(
        "--model", default=None,
        help="Model ID (default: claude-opus-4-5 for anthropic, gpt-5.4 for openai)",
    )
    p_ext.add_argument("--concurrency", type=int, default=5)
    p_ext.add_argument("--flush-every", type=int, default=5)
    p_ext.add_argument("--no-skip-existing", action="store_true")

    # ---- prepare ----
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
    p_prep.add_argument("--val-frac", type=float, default=0.15)
    p_prep.add_argument("--test-frac", type=float, default=0.15)

    # ---- finetune ----
    p_ft = sub.add_parser(
        "finetune",
        help="Upload training JSONL and launch a fine-tuning job on OpenAI",
    )
    p_ft.add_argument("--train-file", default="out/train_pu.jsonl",
                      help="Path to train_pu.jsonl produced by 'prepare'")
    p_ft.add_argument("--base-model", default="gpt-4.1")
    p_ft.add_argument("--suffix", default="scale-up-score")
    p_ft.add_argument("--no-poll", action="store_true",
                      help="Create job but do not wait for completion")
    p_ft.add_argument("--job-id", default=None,
                      help="Skip upload and monitor an existing job ID instead")

    args = parser.parse_args(argv)

    if args.command == "extract":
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
        )

    elif args.command == "prepare":
        from .curate import prepare_dataset

        prepare_dataset(
            data_path=args.data_path,
            out_dir=args.out_dir,
            seed=args.seed,
            train_frac=args.train_frac,
            val_frac=args.val_frac,
            test_frac=args.test_frac,
        )

    elif args.command == "finetune":
        from .train import poll_job, run_finetune

        if args.job_id:
            poll_job(args.job_id)
        else:
            run_finetune(
                train_file=args.train_file,
                base_model=args.base_model,
                suffix=args.suffix,
                poll=not args.no_poll,
            )


if __name__ == "__main__":
    main()
