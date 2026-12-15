"""
PERTURBATION STUDY (report section D): spelling mistakes in the queries.

We change ONE thing - the typo rate in the queries - and keep everything else the same
(same documents, same model, same BM25 settings). We repeat with 3 random seeds.

Run from the main project folder, for one typo rate:
    python experiments/run_perturbation.py --rate 0.2

On Wulver, the job script runs this once for each rate (0, 0.1, 0.2, 0.3, 0.5).

Output: experiments/results/perturbation/rate_0.2.json
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
from simple_search import (load_scifact, build_bm25, bm25_search, load_model, embed,
                           embedding_search, ndcg_per_query, add_typos)

parser = argparse.ArgumentParser()
parser.add_argument("--rate", type=float, required=True, help="typo rate, e.g. 0.2")
parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
args = parser.parse_args()

here = os.path.dirname(__file__)
out_dir = os.path.join(here, "results", "perturbation")
os.makedirs(out_dir, exist_ok=True)

# use the best BM25 settings from run_main.py (if it was run), else the defaults
k1, b = 1.2, 0.75
main_file = os.path.join(here, "results", "main_results.json")
if os.path.exists(main_file):
    with open(main_file) as f:
        main = json.load(f)
    k1, b = main["bm25_best_k1"], main["bm25_best_b"]
print(f"Typo rate = {args.rate}, BM25 settings k1={k1}, b={b}")

doc_ids, doc_texts, query_ids, query_texts, relevant = load_scifact("test")
bm25 = build_bm25(doc_texts, k1=k1, b=b)
model = load_model()
doc_vecs = embed(model, doc_texts)      # documents do not change, so embed them once

runs = []
for seed in args.seeds:
    noisy_queries = add_typos(query_texts, args.rate, seed)

    bm25_score = np.mean(ndcg_per_query(bm25_search(bm25, noisy_queries, doc_ids),
                                        query_ids, relevant))
    query_vecs = embed(model, noisy_queries)
    model_score = np.mean(ndcg_per_query(embedding_search(query_vecs, doc_vecs, doc_ids),
                                         query_ids, relevant))

    print(f"  seed {seed}: BM25 = {bm25_score:.4f}, model = {model_score:.4f}")
    print(f"     example query: {noisy_queries[0]}")
    runs.append({"seed": seed, "bm25_ndcg10": float(bm25_score),
                 "model_ndcg10": float(model_score), "example_query": noisy_queries[0]})

out_file = os.path.join(out_dir, f"rate_{args.rate}.json")
with open(out_file, "w") as f:
    json.dump({"rate": args.rate, "runs": runs}, f, indent=2)
print(f"Saved: {out_file}")
