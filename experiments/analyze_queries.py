"""
Find the TYPES OF QUERIES where the model's advantage disappears (report section E).

Run AFTER run_main.py:
    python experiments/analyze_queries.py

It splits the test queries into simple groups and compares the two methods in each group:
  - queries WITH numbers (like "5%" or "IL-6") vs WITHOUT numbers
  - SHORT queries (10 words or less) vs LONG queries
It also prints a few queries where BM25 beat the model by the most.

Saves: experiments/results/query_groups.csv
"""

import csv
import os
import re

import numpy as np

here = os.path.dirname(__file__)
rows = []
with open(os.path.join(here, "results", "per_query.csv"), encoding="utf-8") as f:
    for r in csv.DictReader(f):
        r["bm25"] = float(r["bm25_ndcg10"])
        r["model"] = float(r["model_ndcg10"])
        r["words"] = len(r["query_text"].split())
        r["has_number"] = bool(re.search(r"\d", r["query_text"]))
        rows.append(r)

groups = {
    "all queries": rows,
    "with numbers": [r for r in rows if r["has_number"]],
    "without numbers": [r for r in rows if not r["has_number"]],
    "short (<=10 words)": [r for r in rows if r["words"] <= 10],
    "long (>10 words)": [r for r in rows if r["words"] > 10],
}

print(f"{'group':<20} {'count':>5} {'BM25':>7} {'model':>7} {'model - BM25':>13} "
      f"{'model wins':>10} {'BM25 wins':>9}")
out = []
for name, g in groups.items():
    if not g:
        continue
    bm = np.mean([r["bm25"] for r in g])
    mo = np.mean([r["model"] for r in g])
    mw = sum(r["model"] > r["bm25"] for r in g)
    bw = sum(r["bm25"] > r["model"] for r in g)
    print(f"{name:<20} {len(g):>5} {bm:>7.4f} {mo:>7.4f} {mo - bm:>+13.4f} {mw:>10} {bw:>9}")
    out.append([name, len(g), round(bm, 4), round(mo, 4), round(mo - bm, 4), mw, bw])

with open(os.path.join(here, "results", "query_groups.csv"), "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["group", "count", "bm25_mean", "model_mean", "difference",
                     "model_wins", "bm25_wins"])
    writer.writerows(out)

print("\nQueries where BM25 beat the model by the most:")
for r in sorted(rows, key=lambda r: r["model"] - r["bm25"])[:5]:
    print(f"  BM25={r['bm25']:.2f} model={r['model']:.2f} | {r['query_text']}")

print("\nQueries where the model beat BM25 by the most:")
for r in sorted(rows, key=lambda r: r["bm25"] - r["model"])[:5]:
    print(f"  BM25={r['bm25']:.2f} model={r['model']:.2f} | {r['query_text']}")

print("\nSaved: experiments/results/query_groups.csv")
