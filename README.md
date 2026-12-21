# Searching by Meaning vs. Keywords: all-MiniLM-L6-v2 vs. BM25 on SciFact

> **Approved claim:** "I claim that the sentence-embedding model all-MiniLM-L6-v2 finds relevant documents more accurately than a BM25 keyword-search baseline on the SciFact dataset (measured by nDCG@10), and I will identify the types of queries where the advantage disappears."

**DS 677 Deep Learning, Fall 2026 · Model Review and Demo track · Individual project**

Author: Anjali Panchal (arp23)

- **Report (PDF):** https://njit0-my.sharepoint.com/:w:/g/personal/arp23_njit_edu/cQpjPLOIJULyQpHNcOGDKsNjEgUDYd0DB8J6tJd4k3Zjhifl_Q
- **Video presentation:** [Watch the video on Zoom](https://njit-edu.zoom.us/rec/share/W9QQQQNaf1Xb82Ip6MbxtE3oYJsk_jGvi9kJKxz8OHd-XKcROBbR1Gs7ITRSbL4m.isyDiIevNOIFEUc0?startTime=1797859342000)
- **Model:** [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- **Dataset:** [mteb/scifact](https://huggingface.co/datasets/mteb/scifact)

## What this project does

| Report section | What we do | Code |
|---|---|---|
| A. Model and Claim | Explain the model and the claim | `demo/demo.ipynb` |
| B. Baseline | BM25 keyword search, tuned on the train queries | `experiments/run_main.py` |
| C. Replication Anchor | Reproduce the model's published nDCG@10 on SciFact (MTEB) | `experiments/run_main.py` |
| D. Perturbation Study | Robustness probe: spelling mistakes in queries (5 rates × 3 seeds), run on Wulver | `experiments/run_perturbation.py`, `experiments/wulver/` |
| E. Analysis | Which query types lose the model's advantage | `experiments/analyze_queries.py` |

## Folder layout

```
README.md             # this file (claim at the top)
requirements.txt      # Python packages
report/               # report source and final PDF
src/simple_search.py  # all the main functions (data, BM25, model, nDCG@10, typos)
experiments/          # experiment scripts and results
└── wulver/           # Wulver job scripts and logs
demo/demo.ipynb       # self-contained demo notebook (runs in Google Colab)
```

## How to run

**Demo:** open `demo/demo.ipynb` in Google Colab and run all cells.

**Full experiments on Wulver** (from the main project folder):

```bash
bash experiments/wulver/setup_wulver.sh           # one time: environment + downloads
sbatch experiments/wulver/main_job.sh             # baseline + model + replication + query analysis
sbatch experiments/wulver/perturbation_job.sh     # typo study (after the main job finishes)
python experiments/make_plots.py                  # figure + table (after all typo jobs finish)
```

**On your own computer:** `pip install -r requirements.txt`, then run the same Python scripts with `python`.
