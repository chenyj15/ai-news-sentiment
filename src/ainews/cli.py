"""Command line: ``ainews <stage>``. Each stage reads the previous stage's files."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from ainews import config


def cmd_download(args) -> int:
    import requests

    target = config.raw_file()
    if target.exists() and not args.force:
        print(f"{target} exists; use --force to download again")
        return 0
    target.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(config.RAW_URL, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        tmp = target.with_suffix(".part")
        with open(tmp, "wb") as fh:
            for chunk in resp.iter_content(1 << 20):
                fh.write(chunk)
    tmp.replace(target)
    print(f"wrote {target}")
    return 0


def cmd_clean(args) -> int:
    from ainews import clean

    stats = clean.run(
        config.raw_file(),
        config.interim_dir(),
        limit=args.limit or None,
        workers=args.workers or None,
        pass1_only=args.pass1_only,
    )
    print(json.dumps(stats, indent=2))
    return 0


def cmd_dedup(args) -> int:
    from ainews import dedup

    d = config.interim_dir()
    print(json.dumps(dedup.run(d / "docs.parquet", d), indent=2))
    return 0


def cmd_label_sheet(args) -> int:
    from ainews import labeling

    out = config.LABELING_DIR
    if (out / "labels.xlsx").exists() and not args.force:
        print(f"{out / 'labels.xlsx'} exists (it may hold your labels); use --force to rebuild")
        return 1
    print(json.dumps(labeling.build(config.interim_dir(), out), indent=2, default=str))
    return 0


def cmd_import_labels(args) -> int:
    from ainews import evaluate, labeling

    out = labeling.import_labels(Path(args.path), config.LABELING_DIR, config.interim_dir())
    out["report"] = evaluate.label_report(config.LABELING_DIR, config.RESULTS_DIR)
    print(json.dumps(out, indent=2))
    return 0


def cmd_train_old_model(args) -> int:
    from ainews import sentiment

    print(json.dumps(sentiment.train_old_model(), indent=2))
    return 0


def cmd_predict(args) -> int:
    import pandas as pd

    from ainews import sentiment

    labels = pd.read_csv(config.LABELING_DIR / "labels.csv")
    runs = list(sentiment.RUNS) if args.run == "all" else [args.run]
    for run in runs:
        path = sentiment.predict_run(run, labels, config.interim_dir(), PRED_DIR)
        print(f"{run}: {path}")
    return 0


def cmd_evaluate(args) -> int:
    from ainews import evaluate

    print(
        json.dumps(
            evaluate.sentiment_report(config.LABELING_DIR, PRED_DIR, config.RESULTS_DIR), indent=2
        )
    )
    return 0


PRED_DIR = config.ROOT / "data" / "predictions"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ainews", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("download", help="download the raw news parquet")
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_download)

    p = sub.add_parser("clean", help="boilerplate removal, leads, source types")
    p.add_argument("--limit", type=int, default=0, help="only the first N rows (development)")
    p.add_argument("--workers", type=int, default=0, help="processes (default: CPUs - 1)")
    p.add_argument("--pass1-only", action="store_true", help="only find boilerplate (cached)")
    p.set_defaults(fn=cmd_clean)

    p = sub.add_parser("dedup", help="exact and near-duplicate clusters")
    p.set_defaults(fn=cmd_dedup)

    p = sub.add_parser("label-sheet", help="write labeling/labels.xlsx")
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_label_sheet)

    p = sub.add_parser("import-labels", help="read a filled workbook into labeling/labels.csv")
    p.add_argument("path")
    p.set_defaults(fn=cmd_import_labels)

    p = sub.add_parser("train-old-model", help="re-train the original DistilBERT model")
    p.set_defaults(fn=cmd_train_old_model)

    p = sub.add_parser("predict", help="run a model on the labelled items")
    p.add_argument(
        "run",
        help="one of: "
        + ", ".join(
            [
                "all",
                "old_pipeline",
                "old_distilbert",
                "finbert",
                "twitter_roberta",
                "llm_zero_shot",
                "llm_few_shot",
            ]
        ),
    )
    p.set_defaults(fn=cmd_predict)

    p = sub.add_parser("evaluate", help="docs/results/SENTIMENT.md from the predictions")
    p.set_defaults(fn=cmd_evaluate)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
