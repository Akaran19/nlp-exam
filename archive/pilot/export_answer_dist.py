"""Export per-step distance from the correct answer for the explorer page (site/answers.json).

Same measure as make_reasoning_paths.py: cosine distance between a step's MiniLM embedding and the embedding of the
dataset's expected answer; the problem text is the first point. Rows follow the step order in ee_step_metrics.csv.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from minilm import MiniLM
from pipeline import HAND_CHECK, load

HERE = Path(__file__).parent
sm = pd.read_csv(HERE / "ee_step_metrics.csv")
E = np.load(HERE / "step_embeddings.npy")
probs = load().drop_duplicates("problem_id").set_index("problem_id")
enc = MiniLM()

out = {}
for pid in sorted(sm.problem_id.unique()):
    q = enc.encode([probs.problem[pid]])[0]
    a = enc.encode([str(probs.expected_answer[pid])])[0]
    row = {"q": round(float(1 - q @ a), 4)}
    for src, key in (("human", "h"), ("model", "m")):
        g = sm[(sm.problem_id == pid) & (sm.source == src)].sort_values("step_idx")
        row[key] = [round(float(v), 4) for v in 1 - E[g.index] @ a]
    row["wrong"] = pid in HAND_CHECK and not HAND_CHECK[pid][0]
    out[int(pid)] = row

(HERE / "site" / "answers.json").write_text(json.dumps(out, separators=(",", ":")))
print(len(out), "problems written")
