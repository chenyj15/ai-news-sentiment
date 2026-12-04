"""Sentiment classifiers behind one interface, and the runs compared in the report.

Every run sees the same input: the title and the extracted lead, exactly as labelled. The
exception is ``old_pipeline``, which reproduces the original project: the original model
(DistilBERT fine-tuned on financial tweets, same hyper-parameters) applied to the lead built
the original way (the first three sentences of the whole flattened page).

The transformer stack is imported lazily so the rest of the package runs without it.
"""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import requests

from ainews import config

log = logging.getLogger(__name__)

SENTIMENT = ("positive", "neutral", "negative")
LABELS = SENTIMENT + ("off_topic",)
MODELS_DIR = config.ROOT / "data" / "models"
OLD_MODEL_DIR = MODELS_DIR / "old_distilbert"


def model_input(title: str, lead: str) -> str:
    title, lead = (title or "").strip(), (lead or "").strip()
    if not title:
        return lead
    return f"{title}{'' if title.endswith(('.', '!', '?')) else '.'} {lead}".strip()


def _device():
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    return 0 if torch.cuda.is_available() else -1


@dataclass
class HFModel:
    name: str
    model_id: str
    label_map: dict[str, str]
    max_length: int = 256
    batch_size: int = 16

    def predict(self, texts: Sequence[str]) -> list[str]:
        from transformers import pipeline

        clf = pipeline(
            "text-classification",
            model=str(self.model_id),
            device=_device(),
            truncation=True,
            max_length=self.max_length,
        )
        out = clf(list(texts), batch_size=self.batch_size)
        return [self.label_map[o["label"].lower()] for o in out]


LLM_SYSTEM = """You label the tone of news about artificial intelligence for a research dataset.
Read the title and lead and answer with exactly one word.

positive: clearly favourable for the AI company, product or technology it is about: growth,
  profit or share-price gains, funding, a successful launch or adoption, a partnership framed
  as a win, an award, a breakthrough, praise.
negative: clearly unfavourable: lawsuits, regulatory penalties or bans, losses or declines,
  layoffs, failures, accidents or harm, scams, security breaches, criticism, or a story whose
  main point is a risk or warning.
neutral: factual reporting or an announcement with no clear direction, mixed news, a how-to
  or explainer, or an opinion whose direction is unclear.
off_topic: not really about AI (AI is only mentioned in passing), or the text is not an
  article at all (a product page, a menu, a job ad).

Judge only from the text given. Judge press releases by their own wording.
Answer with one word: positive, neutral, negative or off_topic."""

_LABEL_WORD = re.compile(r"\b(positive|neutral|negative|off[ _-]?topic)\b", re.IGNORECASE)


def parse_label(reply: str) -> str:
    m = _LABEL_WORD.search(reply or "")
    if not m:
        return "unparsed"
    word = m.group(1).lower().replace("-", "_").replace(" ", "_")
    return "off_topic" if word.startswith("off") else word


@dataclass
class OllamaModel:
    name: str
    model: str = "qwen2.5:7b"
    base_url: str = field(
        default_factory=lambda: os.getenv("AINEWS_OLLAMA", "http://localhost:11434")
    )
    fewshot: list[tuple[str, str]] = field(default_factory=list)
    num_ctx: int = 4096

    def messages(self, text: str) -> list[dict]:
        msgs = [{"role": "system", "content": LLM_SYSTEM}]
        for ex_text, ex_label in self.fewshot:
            msgs += [
                {"role": "user", "content": ex_text},
                {"role": "assistant", "content": ex_label},
            ]
        return msgs + [{"role": "user", "content": text}]

    def predict(self, texts: Sequence[str]) -> list[str]:
        out = []
        for i, text in enumerate(texts):
            resp = requests.post(
                f"{self.base_url.rstrip('/')}/api/chat",
                json={
                    "model": self.model,
                    "messages": self.messages(text),
                    "stream": False,
                    "options": {"temperature": 0, "seed": 7, "num_ctx": self.num_ctx},
                },
                timeout=300,
            )
            resp.raise_for_status()
            out.append(parse_label(resp.json()["message"]["content"]))
            if (i + 1) % 25 == 0:
                log.info("%s: %d/%d", self.name, i + 1, len(texts))
        return out


def build_model(name: str, fewshot: list[tuple[str, str]] | None = None):
    llm = os.getenv("AINEWS_LLM", "qwen2.5:7b")
    registry = {
        "finbert": lambda: HFModel(
            "finbert",
            "ProsusAI/finbert",
            {"positive": "positive", "neutral": "neutral", "negative": "negative"},
            max_length=512,
        ),
        "twitter_roberta": lambda: HFModel(
            "twitter_roberta",
            "cardiffnlp/twitter-roberta-base-sentiment-latest",
            {"positive": "positive", "neutral": "neutral", "negative": "negative"},
            max_length=512,
        ),
        "old_distilbert": lambda: HFModel(
            "old_distilbert",
            str(OLD_MODEL_DIR),
            {"label_0": "negative", "label_1": "positive", "label_2": "neutral"},
            max_length=256,
        ),
        "llm": lambda: OllamaModel("llm", llm, fewshot=fewshot or []),
    }
    return registry[name]()


# run name -> (model, which lead it reads, few-shot?)
RUNS: dict[str, tuple[str, str, bool]] = {
    "old_pipeline": ("old_distilbert", "old", False),
    "old_distilbert": ("old_distilbert", "new", False),
    "finbert": ("finbert", "new", False),
    "twitter_roberta": ("twitter_roberta", "new", False),
    "llm_zero_shot": ("llm", "new", False),
    "llm_few_shot": ("llm", "new", True),
}


def fewshot_examples(labels: pd.DataFrame, items: pd.DataFrame, per_class: int = 2) -> pd.DataFrame:
    """Worked examples for the few-shot prompt: the first items of each class in the dev
    split. They are excluded when scoring dev and never come from test."""
    dev = labels[labels["split"] == "dev"].merge(items, on="item_id").sort_values("item_id")
    picked = [dev[dev["label"] == c].head(per_class) for c in LABELS]
    return pd.concat(picked)


def labelled_inputs(interim: Path, labels: pd.DataFrame) -> pd.DataFrame:
    shown = pd.read_parquet(interim / "labelled_items.parquet")
    old = pd.read_parquet(interim / "docs.parquet", columns=["doc_id", "title", "old_lead"])
    df = labels[["item_id", "doc_id"]].merge(shown[["item_id", "title", "lead"]], on="item_id")
    df = df.merge(old[["doc_id", "old_lead"]], on="doc_id")
    df["text_new"] = [model_input(t, ld) for t, ld in zip(df["title"], df["lead"], strict=True)]
    df["text_old"] = df["old_lead"].fillna("")
    return df


def predict_run(run: str, labels: pd.DataFrame, interim: Path, out_dir: Path) -> Path:
    model_name, which, few = RUNS[run]
    inputs = labelled_inputs(interim, labels)
    fewshot, fewshot_ids = [], []
    if few:
        ex = fewshot_examples(labels, inputs[["item_id", "title", "lead"]])
        fewshot = [
            (model_input(t, ld), lab)
            for t, ld, lab in zip(ex["title"], ex["lead"], ex["label"], strict=True)
        ]
        fewshot_ids = ex["item_id"].tolist()
    model = build_model(model_name, fewshot)
    texts = inputs["text_new" if which == "new" else "text_old"].tolist()
    preds = model.predict(texts)
    out = pd.DataFrame({"item_id": inputs["item_id"], "pred": preds})
    out["in_prompt"] = out["item_id"].isin(fewshot_ids)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"items_{run}.parquet"
    out.to_parquet(path, index=False)
    meta = {
        "run": run,
        "model": getattr(model, "model_id", getattr(model, "model", "")),
        "input": which,
        "fewshot_ids": fewshot_ids,
    }
    (out_dir / f"items_{run}.json").write_text(json.dumps(meta, indent=2) + "\n")
    return path


def train_old_model(out_dir: Path = OLD_MODEL_DIR) -> dict:
    """Re-train the original project's model with its exact settings (notebook C)."""
    from datasets import load_dataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    set_seed(42)
    ds = load_dataset("zeroshot/twitter-financial-news-sentiment")
    tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    model = AutoModelForSequenceClassification.from_pretrained(
        "distilbert-base-uncased", num_labels=3
    )
    tokenized = ds.map(lambda b: tok(b["text"], truncation=True, max_length=128), batched=True)

    def metrics(pred):
        import numpy as np

        acc = float(np.mean(pred.predictions.argmax(-1) == pred.label_ids))
        return {"accuracy": acc}

    args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=2,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="no",
        logging_steps=100,
        report_to="none",
        seed=42,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        data_collator=DataCollatorWithPadding(tokenizer=tok),
        processing_class=tok,
        compute_metrics=metrics,
    )
    trainer.train()
    result = trainer.evaluate()
    trainer.save_model(str(out_dir))
    tok.save_pretrained(str(out_dir))
    (out_dir / "train_metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
