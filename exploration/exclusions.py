"""Problems left out of the main analysis: wrong or incomplete final answers, or a faulty question.

A problem is dropped for BOTH groups, because the analyses are paired by problem. The list is keyed by a hash of the
problem text, since exploration/ and pilot/ number the problems differently (pilot_id is only for reading).
The counterexamples behind the list are checked in scripts/verify_exclusions.py.
"""
import hashlib
from pathlib import Path

import pandas as pd

CSV = Path(__file__).with_name("exclusions.csv")


def problem_hash(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()[:10]


def drop_excluded(df: pd.DataFrame) -> pd.DataFrame:
    """Remove excluded problems; problem_id keeps its original numbering."""
    excluded = set(pd.read_csv(CSV)["hash"])
    h = df["problem"].map(problem_hash)
    missing = excluded - set(h)
    if missing:
        raise ValueError(f"excluded problems not found in the data: {missing}")
    return df[~h.isin(excluded)].reset_index(drop=True)
