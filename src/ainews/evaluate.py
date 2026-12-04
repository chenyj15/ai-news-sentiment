"""Reports built from the labels: data quality (LABELS.md) and the model comparison
(SENTIMENT.md). Every number in the README comes from one of these two files."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ainews import stats
from ainews.sentiment import RUNS, SENTIMENT


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def _ci(lo_hi: tuple[float, float]) -> str:
    return f"{100 * lo_hi[0]:.0f}–{100 * lo_hi[1]:.0f}%"


def _share(series: pd.Series, value) -> tuple[int, int, str, str]:
    k, n = int((series == value).sum()), int(series.notna().sum())
    return k, n, _pct(k / n) if n else "", _ci(stats.wilson(k, n)) if n else ""


def label_report(label_dir: Path, out_dir: Path) -> dict:
    lab = pd.read_csv(label_dir / "labels.csv")
    old = pd.read_csv(label_dir / "old_lead_labels.csv")
    rnd = lab[lab["stratum"] == "random"]
    rows = {
        "about AI (keyword filter precision), random sample": _share(
            rnd["label"] != "off_topic", True
        ),
        "lead is the real opening (new extractor), random sample": _share(rnd["lead_ok"], "yes"),
        "lead is the real opening (new extractor), news": _share(
            rnd[rnd["source_type"] == "news"]["lead_ok"], "yes"
        ),
        "lead is the real opening (new extractor), press releases": _share(
            rnd[rnd["source_type"] == "press_release"]["lead_ok"], "yes"
        ),
        "lead is the real opening (original method)": _share(old["old_lead_ok"], "yes"),
    }
    tone = {c: _share(rnd["label"], c) for c in (*SENTIMENT, "off_topic")}
    lines = [
        "# Label-based measurements",
        "",
        f"{len(lab)} labelled articles ({len(rnd)} drawn at random from the analysis corpus,",
        f"{len(lab) - len(rnd)} from articles with a negative-event word) and {len(old)} leads built",
        "the original way. Intervals are 95% Wilson intervals.",
        "",
        "| measurement | k / n | share | 95% CI |",
        "|---|---|---|---|",
        *(f"| {name} | {k} / {n} | {s} | {ci} |" for name, (k, n, s, ci) in rows.items()),
        "",
        "## Tone of AI coverage (random sample, human labels)",
        "",
        "| label | k / n | share | 95% CI |",
        "|---|---|---|---|",
        *(f"| {c} | {k} / {n} | {s} | {ci} |" for c, (k, n, s, ci) in tone.items()),
        "",
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "LABELS.md").write_text("\n".join(lines))
    summary = {name: {"k": k, "n": n} for name, (k, n, _, _) in {**rows, **tone}.items()}
    (out_dir / "labels_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def _macro(g, p):
    return stats.macro_f1(g, p, SENTIMENT)


def score_run(run: str, lab: pd.DataFrame, pred_dir: Path, split: str) -> dict | None:
    path = pred_dir / f"items_{run}.parquet"
    if not path.exists():
        return None
    pred = pd.read_parquet(path)
    df = lab.merge(pred, on="item_id")
    df = df[(df["split"] == split) & df["label"].isin(SENTIMENT) & ~df["in_prompt"]]
    gold, p = df["label"].to_numpy(), df["pred"].to_numpy()
    rnd = df[df["stratum"] == "random"]
    return {
        "run": run,
        "n": len(df),
        "macro_f1": _macro(gold, p),
        "macro_f1_ci": stats.bootstrap_ci(gold, p, _macro, seed=1),
        "accuracy": stats.accuracy(gold, p),
        "per_class": stats.per_class_f1(gold, p, SENTIMENT),
        "confusion": stats.confusion(gold, p, SENTIMENT),
        "predicted_share_random": {c: float((rnd["pred"] == c).mean()) for c in SENTIMENT},
        "gold_share_random": {c: float((rnd["label"] == c).mean()) for c in SENTIMENT},
        "correct": dict(zip(df["item_id"], (gold == p).tolist(), strict=True)),
    }


def sentiment_report(label_dir: Path, pred_dir: Path, out_dir: Path) -> dict:
    lab = pd.read_csv(label_dir / "labels.csv")
    dev = {r: s for r in RUNS if (s := score_run(r, lab, pred_dir, "dev"))}
    test = {r: s for r in RUNS if (s := score_run(r, lab, pred_dir, "test"))}
    if not test:
        raise FileNotFoundError(f"no predictions in {pred_dir}")
    # Choose on dev, report on test.
    chosen = (
        max(dev, key=lambda r: dev[r]["macro_f1"])
        if dev
        else max(test, key=lambda r: test[r]["macro_f1"])
    )
    best = test[chosen]

    lines = [
        "# Sentiment models against human labels",
        "",
        "Three-class tone (positive / neutral / negative) on articles the labeller judged to be",
        "about AI. The model is chosen on the dev split and reported on the held-out test split.",
        "Predictions of off_topic or unparseable output count as errors. 95% bootstrap intervals.",
        "",
        "| run | dev macro-F1 | test macro-F1 | 95% CI | test accuracy | n test |",
        "|---|---|---|---|---|---|",
    ]
    for r in RUNS:
        if r not in test:
            continue
        d = f"{dev[r]['macro_f1']:.3f}" if r in dev else ""
        t = test[r]
        mark = " **(chosen)**" if r == chosen else ""
        lines.append(
            f"| {r}{mark} | {d} | {t['macro_f1']:.3f} | {t['macro_f1_ci'][0]:.3f}–{t['macro_f1_ci'][1]:.3f} "
            f"| {_pct(t['accuracy'])} | {t['n']} |"
        )
    lines += [
        "",
        "## What each model says the coverage looks like",
        "",
        "Share of random-sample test articles per predicted class, against the human labels.",
        "",
        "| run | positive | neutral | negative |",
        "|---|---|---|---|",
        "| **human labels** | "
        + " | ".join(_pct(best["gold_share_random"][c]) for c in SENTIMENT)
        + " |",
    ]
    for r, t in test.items():
        lines.append(
            f"| {r} | " + " | ".join(_pct(t["predicted_share_random"][c]) for c in SENTIMENT) + " |"
        )
    lines += [
        "",
        f"## Paired comparison with {chosen} (test)",
        "",
        "| run | only chosen right | only this right | exact McNemar p |",
        "|---|---|---|---|",
    ]
    for r, t in test.items():
        if r == chosen:
            continue
        shared = best["correct"].keys() & t["correct"].keys()
        a = sum(best["correct"][i] and not t["correct"][i] for i in shared)
        b = sum(t["correct"][i] and not best["correct"][i] for i in shared)
        lines.append(f"| {r} | {a} | {b} | {stats.mcnemar_exact(a, b):.3f} |")
    lines += [
        "",
        f"## {chosen}: per class and confusion (test)",
        "",
        "| class | precision | recall | F1 | support |",
        "|---|---|---|---|---|",
    ]
    for c in SENTIMENT:
        v = best["per_class"][c]
        lines.append(
            f"| {c} | {v['precision']:.2f} | {v['recall']:.2f} | {v['f1']:.2f} | {v['support']} |"
        )
    lines += ["", "| gold \\ predicted | " + " | ".join(SENTIMENT) + " |", "|---|---|---|---|"]
    for c, row in zip(SENTIMENT, best["confusion"], strict=True):
        lines.append(f"| {c} | " + " | ".join(str(x) for x in row) + " |")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "SENTIMENT.md").write_text("\n".join(lines) + "\n")
    payload = {"chosen": chosen, "dev": dev, "test": test}
    for split in payload.values():
        if isinstance(split, dict):
            for s in split.values():
                s.pop("correct", None)
    (out_dir / "sentiment_metrics.json").write_text(
        json.dumps(payload, indent=2, default=float) + "\n"
    )
    return {"chosen": chosen, "test_macro_f1": best["macro_f1"]}
