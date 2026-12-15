"""
MAIN EXPERIMENT (report sections B and C)

  Step 1. Tune BM25 fairly: try a few settings on the TRAIN queries, keep the best.
  Step 2. Test BM25 (baseline) on the TEST queries.
  Step 3. Test the model (all-MiniLM-L6-v2) on the TEST queries.
  Step 4. Compare the model's score with the published MTEB score (replication).

Run from the main project folder:
    python experiments/run_main.py

Outputs (in experiments/results/):
    main_results.json - the main numbers
    per_query.csv     - the score of each method for every test query
"""

import csv
import json
import os
import sys

import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
from simple_search import (load_scifact, build_bm25, bm25_search, load_model, embed,
                           embedding_search, ndcg_per_query)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# Published nDCG@10 of all-MiniLM-L6-v2 on SciFact (MTEB leaderboard).
# Check this number on the leaderboard and update it if it is different.
PUBLISHED_MODEL_SCORE = 0.645

# ---------------------------------------------------------------- Step 1
print("Step 1: tuning BM25 on the TRAIN queries ...")
doc_ids, doc_texts, train_qids, train_qtexts, train_rel = load_scifact("train")

best = None
for k1 in [0.9, 1.2, 1.5]:
    for b in [0.4, 0.75, 0.9]:
        bm25 = build_bm25(doc_texts, k1=k1, b=b)
        results = bm25_search(bm25, train_qtexts, doc_ids)
        score = np.mean(ndcg_per_query(results, train_qids, train_rel))
        print(f"   k1={k1}, b={b}: train nDCG@10 = {score:.4f}")
        if best is None or score > best[0]:
            best = (score, k1, b)

_, best_k1, best_b = best
print(f"   Best setting: k1={best_k1}, b={best_b}")

# ---------------------------------------------------------------- Step 2
print("\nStep 2: BM25 on the TEST queries ...")
doc_ids, doc_texts, query_ids, query_texts, relevant = load_scifact("test")
bm25 = build_bm25(doc_texts, k1=best_k1, b=best_b)
bm25_scores = ndcg_per_query(bm25_search(bm25, query_texts, doc_ids), query_ids, relevant)

# also BM25 with default settings, to see if tuning helped
bm25_default = build_bm25(doc_texts)
bm25_default_scores = ndcg_per_query(bm25_search(bm25_default, query_texts, doc_ids),
                                     query_ids, relevant)

# ---------------------------------------------------------------- Step 3
print("\nStep 3: the model on the TEST queries ...")
model = load_model()
doc_vecs = embed(model, doc_texts)
query_vecs = embed(model, query_texts)
model_scores = ndcg_per_query(embedding_search(query_vecs, doc_vecs, doc_ids),
                              query_ids, relevant)

# ---------------------------------------------------------------- Step 4
summary = {
    "num_documents": len(doc_ids),
    "num_test_queries": len(query_ids),
    "bm25_best_k1": best_k1,
    "bm25_best_b": best_b,
    "bm25_default_ndcg10": float(np.mean(bm25_default_scores)),
    "bm25_tuned_ndcg10": float(np.mean(bm25_scores)),
    "model_ndcg10": float(np.mean(model_scores)),
    "published_model_ndcg10": PUBLISHED_MODEL_SCORE,
    "model_wins": int(sum(m > b for m, b in zip(model_scores, bm25_scores))),
    "bm25_wins": int(sum(b > m for m, b in zip(model_scores, bm25_scores))),
    "ties": int(sum(b == m for m, b in zip(model_scores, bm25_scores))),
}
with open(os.path.join(RESULTS_DIR, "main_results.json"), "w") as f:
    json.dump(summary, f, indent=2)

with open(os.path.join(RESULTS_DIR, "per_query.csv"), "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["query_id", "query_text", "bm25_ndcg10", "model_ndcg10"])
    for q, t, b, m in zip(query_ids, query_texts, bm25_scores, model_scores):
        writer.writerow([q, t, round(b, 4), round(m, 4)])

print("\n================ RESULTS ================")
print(f"Documents: {summary['num_documents']}, test queries: {summary['num_test_queries']}")
print(f"BM25 (default k1=1.2, b=0.75): nDCG@10 = {summary['bm25_default_ndcg10']:.4f}")
print(f"BM25 (tuned k1={best_k1}, b={best_b}):  nDCG@10 = {summary['bm25_tuned_ndcg10']:.4f}")
print(f"Model all-MiniLM-L6-v2:        nDCG@10 = {summary['model_ndcg10']:.4f}")
print(f"Published model score (MTEB):  nDCG@10 = {PUBLISHED_MODEL_SCORE:.4f}")
print(f"Difference from published:     {summary['model_ndcg10'] - PUBLISHED_MODEL_SCORE:+.4f}")
print(f"Per query: model better on {summary['model_wins']}, "
      f"BM25 better on {summary['bm25_wins']}, tie on {summary['ties']}")
print("Saved: experiments/results/main_results.json and per_query.csv")
