"""Build the labelling workbook from the cleaned corpus, and read the labels back.

The sample is 300 articles from the analysis corpus (canonical copy, has a lead, news or
press release, about AI in the title or lead): 230 drawn at random and 70 drawn at random
from articles whose title or lead contains a negative-event word, so the rare negative class
has enough examples. Each item is assigned to dev (100) or test (200) before anyone sees a
label; model choices are made on dev and reported on test.

A second sheet asks whether 50 "lead paragraphs" built the way the original notebooks did
are actually the start of an article.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import xxhash
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

LABELS = ("positive", "neutral", "negative", "off_topic")
YES_NO = ("yes", "no")
SEED = 20251203
N_RANDOM, N_ENRICHED, N_DEV, N_OLD = 230, 70, 100, 50

NEGATIVE_EVENT = re.compile(
    r"\b(?:sues?|sued|lawsuits?|ban(?:s|ned)?|fines?|fined|probe|investigat\w*|plunge\w*|"
    r"tumbl\w*|slump\w*|falls?|fell|drops?|dropped|crash\w*|layoffs?|lays? off|cuts? jobs|"
    r"fraud|scams?|hack\w*|breach\w*|leak\w*|warns?|warning|risks?|threat\w*|fails?|failed|"
    r"failure|loss(?:es)?|losing|decline\w*|criticis\w*|backlash|bubble|deepfakes?)\b",
    re.IGNORECASE,
)

GUIDE = [
    (
        "任务 / Task",
        "读标题和导语，在 label 列选一项；再在 lead_ok 列判断这段导语是不是文章真正的开头。"
        " Read the title and lead; choose a label, then say whether the lead is the real opening.",
    ),
    (
        "positive",
        "对文中 AI 公司、产品或技术明显利好或正面：增长、盈利或股价上涨、融资、成功发布或被采用、"
        "合作被写成成果、获奖、突破、赞扬。",
    ),
    (
        "negative",
        "明显不利：诉讼、监管处罚或禁令、亏损或下跌、裁员、失败、事故或伤害、诈骗、安全漏洞、"
        "批评，或以风险、警告为主要内容。",
    ),
    ("neutral", "事实陈述或公告，没有明显倾向；正负混合；教程、解释；观点但方向不清楚。"),
    (
        "off_topic",
        "其实不是在讲 AI（只是顺带提到），或者这段文字根本不是文章（商品页、菜单、招聘等）。",
    ),
    ("lead_ok = yes", "这段文字确实是一篇文章的开头，允许有一点残缺。"),
    ("lead_ok = no", "主要是菜单、广告、图片说明、日期署名等页面元素，或者明显是文章中间的某段。"),
    (
        "规则 / Rules",
        "只根据表里的标题和导语判断，不要去搜原文。新闻稿按文字本身的语气判断。"
        "拿不准就选 neutral，并在 note 里写一句原因。可以分几次标，记得保存。",
    ),
    ("old_leads 表", "另一张表只问一件事：这段文字是不是文章真正的开头（yes / no）。"),
]


def analysis_corpus(interim: Path) -> pd.DataFrame:
    docs = pd.read_parquet(
        interim / "docs.parquet",
        columns=[
            "doc_id",
            "url",
            "host",
            "date",
            "title",
            "lead",
            "source_type",
            "ai_in_title_or_lead",
        ],
    )
    dedup = pd.read_parquet(interim / "dedup.parquet", columns=["doc_id", "is_canonical"])
    df = docs.merge(dedup, on="doc_id")
    keep = (
        df["is_canonical"]
        & (df["lead"].str.len() > 0)
        & df["source_type"].isin(["news", "press_release"])
        & df["ai_in_title_or_lead"]
    )
    return df[keep].reset_index(drop=True)


def draw_sample(
    corpus: pd.DataFrame,
    n_random: int = N_RANDOM,
    n_enriched: int = N_ENRICHED,
    n_dev: int = N_DEV,
) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(corpus))
    random_part = corpus.iloc[order[:n_random]].assign(stratum="random")
    rest = corpus.iloc[order[n_random:]]
    neg = rest[(rest["title"] + " " + rest["lead"]).str.contains(NEGATIVE_EVENT)]
    enriched = neg.iloc[rng.permutation(len(neg))[:n_enriched]].assign(stratum="negative_enriched")
    sample = pd.concat([random_part, enriched], ignore_index=True)
    sample = sample.iloc[rng.permutation(len(sample))].reset_index(drop=True)
    sample["item_id"] = [f"S{i + 1:03d}" for i in range(len(sample))]
    # Dev/test split, stratified so both strata appear in both splits.
    sample["split"] = "test"
    for _, g in sample.groupby("stratum"):
        k = round(n_dev * len(g) / len(sample))
        sample.loc[g.index[:k], "split"] = "dev"
    return sample


def draw_old_leads(interim: Path, n: int = N_OLD) -> pd.DataFrame:
    docs = pd.read_parquet(
        interim / "docs.parquet", columns=["doc_id", "url", "old_lead", "old_filter_match"]
    )
    pool = docs[docs["old_filter_match"] & (docs["old_lead"].str.len() > 0)]
    rng = np.random.default_rng(SEED + 1)
    pick = pool.iloc[rng.permutation(len(pool))[:n]].reset_index(drop=True)
    pick["item_id"] = [f"O{i + 1:02d}" for i in range(len(pick))]
    return pick


def _sheet(ws, headers, rows, widths, dropdowns):
    ws.append(headers)
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.fill = PatternFill("solid", fgColor="DDEBF7")
    for row in rows:
        ws.append(row)
    for col, width in widths.items():
        ws.column_dimensions[col].width = width
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
        ws.row_dimensions[row[0].row].height = 96
    ws.freeze_panes = "A2"
    last = len(rows) + 1
    for col, values in dropdowns.items():
        dv = DataValidation(type="list", formula1='"' + ",".join(values) + '"', allow_blank=True)
        dv.error, dv.errorTitle = "请从下拉框里选 / pick from the list", "Invalid"
        ws.add_data_validation(dv)
        dv.add(f"{col}2:{col}{last}")


def write_workbook(sample: pd.DataFrame, old: pd.DataFrame, path: Path) -> None:
    wb = Workbook()
    guide = wb.active
    guide.title = "说明 guidelines"
    for k, v in GUIDE:
        guide.append([k, v])
    guide.column_dimensions["A"].width = 18
    guide.column_dimensions["B"].width = 110
    for row in guide.iter_rows():
        row[0].font = Font(bold=True)
        row[1].alignment = Alignment(wrap_text=True, vertical="top")

    _sheet(
        wb.create_sheet("label"),
        [
            "item_id",
            "title",
            "lead",
            "label (positive / neutral / negative / off_topic)",
            "lead_ok (yes / no)",
            "note",
        ],
        [[r.item_id, r.title, r.lead, None, None, None] for r in sample.itertuples()],
        {"A": 8, "B": 40, "C": 90, "D": 22, "E": 12, "F": 30},
        {"D": LABELS, "E": YES_NO},
    )
    _sheet(
        wb.create_sheet("old_leads"),
        ["item_id", "text", "old_lead_ok (yes / no)", "note"],
        [[r.item_id, r.old_lead, None, None] for r in old.itertuples()],
        {"A": 8, "B": 110, "C": 18, "D": 30},
        {"C": YES_NO},
    )
    wb.active = 1
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


def build(interim: Path, out_dir: Path) -> dict:
    corpus = analysis_corpus(interim)
    sample = draw_sample(corpus)
    old = draw_old_leads(interim)
    out_dir.mkdir(parents=True, exist_ok=True)
    # The item keys hold no article text, so they can be committed.
    sample[["item_id", "doc_id", "url", "date", "source_type", "stratum", "split"]].to_csv(
        out_dir / "items.csv", index=False
    )
    old[["item_id", "doc_id", "url"]].to_csv(out_dir / "old_lead_items.csv", index=False)
    write_workbook(sample, old, out_dir / "labels.xlsx")
    return {
        "corpus": len(corpus),
        "items": len(sample),
        "by_stratum": sample["stratum"].value_counts().to_dict(),
        "by_split": sample["split"].value_counts().to_dict(),
        "old_lead_items": len(old),
    }


def _norm(v) -> str | None:
    if v is None:
        return None
    s = str(v).strip().lower().replace(" ", "_")
    return s or None


def read_labels(xlsx: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Labels from the filled workbook, validated against the allowed values."""
    wb = load_workbook(xlsx, read_only=True)
    rows = list(wb["label"].iter_rows(min_row=2, values_only=True))
    lab = pd.DataFrame(
        [(r[0], _norm(r[3]), _norm(r[4]), r[5]) for r in rows if r and r[0]],
        columns=["item_id", "label", "lead_ok", "note"],
    )
    rows = list(wb["old_leads"].iter_rows(min_row=2, values_only=True))
    old = pd.DataFrame(
        [(r[0], _norm(r[2]), r[3]) for r in rows if r and r[0]],
        columns=["item_id", "old_lead_ok", "note"],
    )
    bad = lab[lab["label"].notna() & ~lab["label"].isin(LABELS)]
    bad_ok = lab[lab["lead_ok"].notna() & ~lab["lead_ok"].isin(YES_NO)]
    if len(bad) or len(bad_ok):
        raise ValueError(
            f"unexpected values: {bad[['item_id', 'label']].to_dict('records')} "
            f"{bad_ok[['item_id', 'lead_ok']].to_dict('records')}"
        )
    return lab, old


def shown_text(xlsx: Path) -> pd.DataFrame:
    """The exact title and lead each item was labelled on."""
    wb = load_workbook(xlsx, read_only=True)
    rows = wb["label"].iter_rows(min_row=2, values_only=True)
    return pd.DataFrame(
        [(r[0], r[1] or "", r[2] or "") for r in rows if r and r[0]],
        columns=["item_id", "title", "lead"],
    )


def text_hash(title: str, lead: str) -> str:
    return xxhash.xxh3_64_hexdigest(f"{title}\n{lead}".encode())


def import_labels(xlsx: Path, out_dir: Path, interim: Path) -> dict:
    """Write labeling/labels.csv and old_lead_labels.csv (no article text, so they can be
    committed) and data/interim/labelled_items.parquet (the text the labels refer to).

    Refuses if the workbook's text differs from the current corpus, so labels can never be
    silently attached to a re-extracted lead."""
    lab, old = read_labels(xlsx)
    items = pd.read_csv(out_dir / "items.csv")
    shown = shown_text(xlsx)
    docs = pd.read_parquet(interim / "docs.parquet", columns=["doc_id", "title", "lead"])
    merged = items.merge(shown, on="item_id").merge(docs, on="doc_id", suffixes=("", "_now"))
    drift = merged[(merged["lead"].str.strip() != merged["lead_now"].str.strip())]
    if len(drift):
        raise ValueError(
            f"{len(drift)} labelled leads differ from the current corpus: "
            f"{drift['item_id'].head(5).tolist()} ..."
        )
    if lab["label"].isna().any() or lab["lead_ok"].isna().any():
        missing = lab[lab["label"].isna() | lab["lead_ok"].isna()]["item_id"].tolist()
        raise ValueError(f"unlabelled items: {missing[:10]} ...")

    merged["text_hash"] = [
        text_hash(t, ld) for t, ld in zip(merged["title"], merged["lead"], strict=True)
    ]
    out = merged[["item_id", "doc_id", "stratum", "split", "source_type", "text_hash"]].merge(
        lab, on="item_id"
    )
    out.to_csv(out_dir / "labels.csv", index=False)
    old_items = pd.read_csv(out_dir / "old_lead_items.csv")
    old_items.merge(old, on="item_id").to_csv(out_dir / "old_lead_labels.csv", index=False)
    merged[["item_id", "doc_id", "title", "lead"]].to_parquet(
        interim / "labelled_items.parquet", index=False
    )
    return {"items": len(out), "old_lead_items": len(old)}
