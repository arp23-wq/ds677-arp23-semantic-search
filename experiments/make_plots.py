"""
Make the figure and table for the perturbation study.

Run AFTER all the perturbation jobs have finished:
    python experiments/make_plots.py

Reads:   experiments/results/perturbation/rate_*.json
Saves:   experiments/results/perturbation_plot.png
         experiments/results/perturbation_table.csv
"""

import csv
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

here = os.path.dirname(__file__)
files = glob.glob(os.path.join(here, "results", "perturbation", "rate_*.json"))
data = []
for path in files:
    with open(path) as f:
        data.append(json.load(f))
data.sort(key=lambda d: d["rate"])

rates, bm25_mean, bm25_std, model_mean, model_std = [], [], [], [], []
for d in data:
    bm = [r["bm25_ndcg10"] for r in d["runs"]]
    mo = [r["model_ndcg10"] for r in d["runs"]]
    rates.append(d["rate"])
    bm25_mean.append(np.mean(bm)); bm25_std.append(np.std(bm))
    model_mean.append(np.mean(mo)); model_std.append(np.std(mo))

# ---- table
print(f"{'typo rate':>9} | {'BM25 mean':>9} {'(std)':>8} | {'model mean':>10} {'(std)':>8} | "
      f"{'BM25 drop':>9} | {'model drop':>10}")
rows = []
for i, r in enumerate(rates):
    bm_drop = (bm25_mean[0] - bm25_mean[i]) / bm25_mean[0] * 100
    mo_drop = (model_mean[0] - model_mean[i]) / model_mean[0] * 100
    print(f"{r:>9} | {bm25_mean[i]:>9.4f} ({bm25_std[i]:.4f}) | {model_mean[i]:>10.4f} "
          f"({model_std[i]:.4f}) | {bm_drop:>8.1f}% | {mo_drop:>9.1f}%")
    rows.append([r, round(bm25_mean[i], 4), round(bm25_std[i], 4), round(model_mean[i], 4),
                 round(model_std[i], 4), round(bm_drop, 1), round(mo_drop, 1)])

with open(os.path.join(here, "results", "perturbation_table.csv"), "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["typo_rate", "bm25_mean", "bm25_std", "model_mean", "model_std",
                     "bm25_drop_percent", "model_drop_percent"])
    writer.writerows(rows)

# ---- plot
plt.figure(figsize=(6, 4))
plt.errorbar(rates, bm25_mean, yerr=bm25_std, marker="o", capsize=4, label="BM25 (baseline)")
plt.errorbar(rates, model_mean, yerr=model_std, marker="s", capsize=4,
             label="all-MiniLM-L6-v2 (model)")
plt.xlabel("Typo rate (chance each word gets a spelling mistake)")
plt.ylabel("nDCG@10 on SciFact test")
plt.title("Search quality with spelling mistakes in queries")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(here, "results", "perturbation_plot.png"), dpi=150)
print("Saved: experiments/results/perturbation_plot.png and perturbation_table.csv")
