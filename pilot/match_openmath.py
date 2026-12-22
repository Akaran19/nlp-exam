"""Match the 50 problems to nvidia/OpenMathReasoning to get a reference answer not copied from the human solutions.

Reads only the metadata columns of the remote Parquet files (~650 MB of 49.5 GB) and caches the deduplicated table.
Problems are matched on normalised text first; the rest get their nearest TF-IDF neighbour, to be checked by eye.
Problems are identified by a hash of their text, because pilot/ and exploration/ number them differently.

Writes openmath_match.csv.   Run from this folder:  python match_openmath.py
"""
import hashlib
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from sklearn.feature_extraction.text import TfidfVectorizer

from pipeline import last_boxed, load, norm_ans

HERE = Path(__file__).parent
CACHE = HERE / "openmath_problems.parquet"
PARTS = HERE / "cache" / "openmath"  # one file per remote file, so an interrupted download resumes
REPO = "datasets/nvidia/OpenMathReasoning/data"
COLS = ["problem", "expected_answer", "problem_type", "problem_source", "pass_rate_72b_tir"]


def norm_problem(s: str) -> str:
    s = re.sub(r"\\[()\[\]]|\$|\\left|\\right|\\[,;!]", "", s)
    return re.sub(r"\s+", "", s).lower()


def read_columns(path: str) -> pd.DataFrame:
    part = PARTS / Path(path).name
    if part.exists():
        return pd.read_parquet(part)
    for attempt in range(4):
        try:
            # cache_type "none": the default read-ahead downloads far more than the requested columns
            with HfFileSystem().open(path, cache_type="none") as f:
                df = pq.read_table(f, columns=COLS, pre_buffer=True).to_pandas()
            df = df.drop_duplicates().assign(split=Path(path).name.split("-")[0])
            df.to_parquet(part.with_suffix(".tmp"))
            part.with_suffix(".tmp").rename(part)
            return df
        except Exception as e:
            err = e
    raise RuntimeError(f"could not read {path}") from err


def openmath() -> pd.DataFrame:
    if not CACHE.exists():
        PARTS.mkdir(parents=True, exist_ok=True)
        pa.set_io_thread_count(32)  # the default of 8 is shared by all files and limits the download
        # genselect is skipped: its "problem" column holds long selection prompts, not the bare problem
        files = [f for k in ("additional_problems", "cot", "tir") for f in HfFileSystem().glob(f"{REPO}/{k}-*.parquet")]
        with ThreadPoolExecutor(32) as ex:
            df = pd.concat(ex.map(read_columns, files), ignore_index=True)
        df.drop_duplicates(COLS).to_parquet(CACHE)
    return pd.read_parquet(CACHE)


def main():
    ours = load()
    ours["key"] = ours.problem.map(norm_problem)
    om = openmath()
    om["key"] = om.problem.map(norm_problem)
    print(len(om), "OpenMathReasoning rows,", om.key.nunique(), "unique problems")

    probs = ours.drop_duplicates("problem_id")
    left = probs[~probs.key.isin(om.key)]
    near = {}
    if len(left):
        pool = om.drop_duplicates("key")
        vec = TfidfVectorizer(token_pattern=r"\w+|[^\w\s]", ngram_range=(1, 2), min_df=1, dtype="float32")
        X = vec.fit_transform(pool.problem)
        S = (vec.transform(left.problem) @ X.T).tocsr()
        for i, pid in enumerate(left.problem_id):
            row = S[i].toarray().ravel()
            near[pid] = (pool.key.iloc[row.argmax()], float(row.max()))

    rows = []
    for p in probs.itertuples():
        key, sim = near.get(p.problem_id, (p.key, 1.0))
        for m in om[om.key == key].drop_duplicates(["expected_answer", "problem_type"]).itertuples():
            r = {"hash": hashlib.sha1(p.problem.encode()).hexdigest()[:10], "pilot_id": p.problem_id,
                 "match": "fuzzy" if p.problem_id in near else "exact", "similarity": round(sim, 3),
                 "problem_type": m.problem_type, "problem_source": m.problem_source,
                 "pass_rate_72b_tir": m.pass_rate_72b_tir, "problem": p.problem, "om_problem": m.problem,
                 "reference": m.expected_answer, "dataset_expected": p.expected_answer}
            for st, name in (("human_stage1", "human"), ("qwq_32b_preview", "qwq")):
                sol = ours[(ours.problem_id == p.problem_id) & (ours.solution_type == st)].solution.iloc[0]
                r[f"{name}_answer"] = last_boxed(sol)
                r[f"{name}_auto"] = norm_ans(r[f"{name}_answer"]) == norm_ans(m.expected_answer)
            r["dataset_auto"] = norm_ans(p.expected_answer) == norm_ans(m.expected_answer)
            rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(HERE / "openmath_match.csv", index=False)
    print(out.match.value_counts().to_string())
    print(out.problem_type.value_counts().to_string())
    print(out[["human_auto", "qwq_auto", "dataset_auto"]].sum().to_string())


if __name__ == "__main__":
    main()
