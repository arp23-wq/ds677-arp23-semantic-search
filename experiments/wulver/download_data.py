"""
Download the model and the SciFact dataset ONCE (run on the Wulver login node).
After this, the batch jobs can load them from the cache without internet.
"""
import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from simple_search import load_scifact, load_model

for split in ["train", "test"]:
    doc_ids, _, query_ids, _, _ = load_scifact(split)
    print(f"{split}: {len(doc_ids)} documents, {len(query_ids)} queries")

model = load_model()
print("Model downloaded:", model)
