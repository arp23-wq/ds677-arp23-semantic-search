"""
All the main tools for this project, in one simple file.

  1. load_scifact()       -> load the SciFact dataset (documents, queries, correct answers)
  2. BM25 keyword search  -> the BASELINE
  3. embedding search     -> the MODEL (all-MiniLM-L6-v2)
  4. ndcg_at_10()         -> the SCORE we use to compare them
  5. add_typos()          -> the PERTURBATION (spelling mistakes in queries)
"""

import math
import random
import re

import numpy as np

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


# ---------------------------------------------------------------------------
# 1. Load the dataset
# ---------------------------------------------------------------------------
def load_scifact(split="test"):
    """
    Load SciFact from Hugging Face (the MTEB copy, "mteb/scifact").

    Returns:
      doc_ids     - list of document ids
      doc_texts   - list of document texts (title + abstract)
      query_ids   - list of query ids (only queries in this split)
      query_texts - list of query texts (scientific claims)
      relevant    - dict: query_id -> {doc_id: relevance score}
                    (these are the "correct answers")
    """
    from datasets import load_dataset

    corpus = load_dataset("mteb/scifact", "corpus")
    corpus = corpus[list(corpus.keys())[0]]        # take the only split
    queries = load_dataset("mteb/scifact", "queries")
    queries = queries[list(queries.keys())[0]]
    qrels = load_dataset("mteb/scifact", "default", split=split)

    doc_ids = [str(x) for x in corpus["_id"]]
    doc_texts = [(t + " " + x).strip() for t, x in zip(corpus["title"], corpus["text"])]

    relevant = {}
    for row in qrels:
        if row["score"] > 0:
            q = str(row["query-id"])
            d = str(row["corpus-id"])
            relevant.setdefault(q, {})[d] = row["score"]

    all_queries = {str(i): t for i, t in zip(queries["_id"], queries["text"])}
    query_ids = [q for q in all_queries if q in relevant]   # keep only this split
    query_texts = [all_queries[q] for q in query_ids]

    return doc_ids, doc_texts, query_ids, query_texts, relevant


# ---------------------------------------------------------------------------
# 2. BM25 keyword search (the baseline)
# ---------------------------------------------------------------------------
def tokenize(text):
    """Make text lowercase and split it into words (letters and numbers only)."""
    return re.findall(r"[a-z0-9]+", text.lower())


def build_bm25(doc_texts, k1=1.2, b=0.75):
    """Build a BM25 index over all documents."""
    from rank_bm25 import BM25Okapi
    return BM25Okapi([tokenize(t) for t in doc_texts], k1=k1, b=b)


def bm25_search(bm25, query_texts, doc_ids, k=10):
    """For each query, return the ids of the top-k documents."""
    results = []
    for q in query_texts:
        scores = bm25.get_scores(tokenize(q))
        top = np.argsort(-scores)[:k]
        results.append([doc_ids[i] for i in top])
    return results


# ---------------------------------------------------------------------------
# 3. Embedding search (the model)
# ---------------------------------------------------------------------------
def load_model():
    """Download (first time) and load all-MiniLM-L6-v2."""
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODEL_NAME)


def embed(model, texts):
    """Turn a list of texts into vectors (384 numbers each). Vectors have length 1."""
    return model.encode(texts, batch_size=64, normalize_embeddings=True,
                        convert_to_numpy=True, show_progress_bar=True)


def embedding_search(query_vecs, doc_vecs, doc_ids, k=10):
    """
    For each query, return the ids of the top-k documents.
    The vectors have length 1, so the dot product = cosine similarity.
    """
    scores = query_vecs @ doc_vecs.T          # shape: (num_queries, num_docs)
    results = []
    for row in scores:
        top = np.argsort(-row)[:k]
        results.append([doc_ids[i] for i in top])
    return results


# ---------------------------------------------------------------------------
# 4. The score: nDCG@10
# ---------------------------------------------------------------------------
def ndcg_at_10(ranked_doc_ids, relevant_for_query):
    """
    nDCG@10 for ONE query.
    ranked_doc_ids     - the documents the search returned, best first
    relevant_for_query - {doc_id: relevance} for this query
    A relevant document near the top counts more than one near the bottom.
    The result is between 0 (bad) and 1 (perfect).
    """
    dcg = 0.0
    for rank, doc_id in enumerate(ranked_doc_ids[:10]):
        dcg += relevant_for_query.get(doc_id, 0) / math.log2(rank + 2)

    best = sorted(relevant_for_query.values(), reverse=True)[:10]
    ideal_dcg = sum(rel / math.log2(rank + 2) for rank, rel in enumerate(best))

    return dcg / ideal_dcg if ideal_dcg > 0 else 0.0


def ndcg_per_query(all_results, query_ids, relevant):
    """nDCG@10 for every query, as a list."""
    return [ndcg_at_10(res, relevant[q]) for res, q in zip(all_results, query_ids)]


# ---------------------------------------------------------------------------
# 5. The perturbation: spelling mistakes
# ---------------------------------------------------------------------------
LETTERS = "abcdefghijklmnopqrstuvwxyz"


def make_typo(word, rng):
    """Make ONE spelling mistake in a word: delete, swap, or replace a letter.
    The first and last letters are never changed."""
    i = rng.randrange(1, len(word) - 1)
    kind = rng.choice(["delete", "swap", "replace"])
    if kind == "delete":
        return word[:i] + word[i + 1:]
    if kind == "swap":
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]
    return word[:i] + rng.choice(LETTERS) + word[i + 1:]


def add_typos(query_texts, rate, seed):
    """
    Add spelling mistakes to every query.
    rate = chance that each word (longer than 3 letters) gets a mistake.
    Example: rate=0.2 -> about 20% of the longer words get one mistake.
    seed makes the random mistakes repeatable.
    """
    rng = random.Random(seed)
    noisy = []
    for text in query_texts:
        words = []
        for w in text.split():
            if len(w) > 3 and rng.random() < rate:
                w = make_typo(w, rng)
            words.append(w)
        noisy.append(" ".join(words))
    return noisy
