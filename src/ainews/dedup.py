"""Stage 2: collapse exact and near-duplicate articles (syndication, re-posts, wire copies).

Exact: same normalised title and lead. Near: MinHash over word 5-grams of title + lead, LSH
banding to find candidates, and an estimated Jaccard similarity of at least 0.8 to merge.
Each cluster keeps one canonical copy: the earliest, then a news source over a press
release, then the shortest URL.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import xxhash

from ainews import config, text

_PRIME_SEED = 20251101
SOURCE_RANK = {"news": 0, "press_release": 1, "non_news": 2}


class UnionFind:
    def __init__(self, n: int):
        self.parent = np.arange(n)

    def find(self, i: int) -> int:
        root = i
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[i] != root:
            self.parent[i], i = root, self.parent[i]
        return root

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def minhash_signatures(docs: list[str], perms: int = config.MINHASH_PERMUTATIONS) -> np.ndarray:
    rng = np.random.default_rng(_PRIME_SEED)
    a = rng.integers(1, 2**63 - 1, size=perms, dtype=np.uint64) | np.uint64(1)
    b = rng.integers(0, 2**63 - 1, size=perms, dtype=np.uint64)
    sig = np.full((len(docs), perms), np.iinfo(np.uint64).max, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for i, doc in enumerate(docs):
            sh = text.shingles(doc)
            if not sh:
                continue
            x = np.fromiter(sh, np.uint64, len(sh))
            sig[i] = (a[:, None] * x[None, :] + b[:, None]).min(axis=1)
    return sig


def near_duplicate_pairs(sig: np.ndarray, bands: int = config.LSH_BANDS) -> set[tuple[int, int]]:
    rows = sig.shape[1] // bands
    buckets: dict[int, list[int]] = defaultdict(list)
    pairs: set[tuple[int, int]] = set()
    for band in range(bands):
        part = np.ascontiguousarray(sig[:, band * rows : (band + 1) * rows])
        buckets.clear()
        for i in range(len(sig)):
            buckets[xxhash.xxh3_64_intdigest(part[i].tobytes())].append(i)
        for members in buckets.values():
            first = members[0]
            for other in members[1:]:
                pairs.add((first, other))
    return {(i, j) for i, j in pairs if np.mean(sig[i] == sig[j]) >= config.NEAR_DUP_JACCARD}


def run(docs_path: Path, out_dir: Path) -> dict:
    cols = ["doc_id", "date", "url", "title_norm", "lead", "source_type"]
    df = pq.read_table(docs_path, columns=cols).to_pandas()
    df["has_lead"] = df["lead"].str.len() > 0
    work = df[df["has_lead"]].reset_index(drop=True)
    uf = UnionFind(len(work))

    # Exact duplicates.
    work["key"] = (
        work["title_norm"] + "|" + work["lead"].str.lower().str.replace(r"\W+", " ", regex=True)
    )
    first_of_key: dict[str, int] = {}
    for i, k in enumerate(work["key"]):
        if k in first_of_key:
            uf.union(first_of_key[k], i)
        else:
            first_of_key[k] = i
    reps = np.array(sorted(first_of_key.values()), dtype=np.int64)

    # Near duplicates among exact-distinct representatives.
    texts = (work["title_norm"].iloc[reps] + " " + work["lead"].iloc[reps]).tolist()
    sig = minhash_signatures(texts)
    near = near_duplicate_pairs(sig)
    for i, j in near:
        uf.union(int(reps[i]), int(reps[j]))

    roots = np.array([uf.find(i) for i in range(len(work))])
    work["cluster"] = roots
    work["rank"] = list(
        zip(
            work["date"].fillna(pd.Timestamp.max.date()),
            work["source_type"].map(SOURCE_RANK).fillna(9),
            work["url"].str.len(),
            work["doc_id"],
            strict=True,
        )
    )
    canonical = work.loc[work.groupby("cluster")["rank"].idxmin(), ["cluster", "doc_id"]]
    canon_of = dict(zip(canonical["cluster"], canonical["doc_id"], strict=True))
    work["canonical_doc_id"] = work["cluster"].map(canon_of)
    work["cluster_size"] = work.groupby("cluster")["doc_id"].transform("size")
    work["is_canonical"] = work["doc_id"] == work["canonical_doc_id"]
    canon_key = work.set_index("doc_id")["key"]
    same_as_canonical = work["key"].to_numpy() == canon_key.loc[work["canonical_doc_id"]].to_numpy()
    work["dup_kind"] = np.where(
        work["is_canonical"], "", np.where(same_as_canonical, "exact", "near")
    )

    out = df[["doc_id"]].merge(
        work[["doc_id", "canonical_doc_id", "cluster_size", "is_canonical", "dup_kind"]],
        on="doc_id",
        how="left",
    )
    out["is_canonical"] = out["is_canonical"].eq(True)
    out["cluster_size"] = out["cluster_size"].fillna(0).astype(int)
    out["dup_kind"] = out["dup_kind"].fillna("no_lead")
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_dir / "dedup.parquet", index=False)

    dups = work[~work["is_canonical"]]
    stats = {
        "docs_with_lead": int(len(work)),
        "clusters": int(work["cluster"].nunique()),
        "duplicates_removed": int(len(dups)),
        "exact_duplicates": int((dups["dup_kind"] == "exact").sum()),
        "near_duplicates": int((dups["dup_kind"] != "exact").sum()),
        "largest_cluster": int(work["cluster_size"].max()) if len(work) else 0,
        "near_pairs_found": len(near),
    }
    (out_dir / "dedup_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats
