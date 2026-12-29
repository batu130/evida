"""Puts the scores of the registered test together: one row per method, data set, fold and situation.

    git fetch origin blind-results
    python merge.py            # reads the five runs from the branch blind-results, writes scores.csv.gz, scores_tabpfn35.csv.gz and tables/

The main run comes first; where a fold had been run twice, its first score is kept.
"""
import io
import subprocess
import sys
from pathlib import Path

import pandas as pd

from analyse import KEY

RUNS = [52388999823, 52391690040, 52494901841, 52495039006, 52496065304]  # main run, TabICL on wide tables, EBM and M-GAM resumed, TabPFN 3.5

if __name__ == "__main__":
    here = Path(__file__).parent
    read = lambda r: subprocess.run(["git", "show", f"origin/blind-results:blind-{r}/tables/scores.csv"], cwd=here, check=True, capture_output=True, text=True).stdout
    S = pd.concat([pd.read_csv(io.StringIO(read(r))) for r in RUNS], ignore_index=True).drop_duplicates(["method"] + KEY, keep="first")
    own = S.method == "TabPFN 3.5"  # obtained with weights that are licensed for non-commercial use only
    S[~own].to_csv(here / "scores.csv.gz", index=False)
    S[own].to_csv(here / "scores_tabpfn35.csv.gz", index=False)
    S.to_csv("/tmp/scores_all.csv", index=False)
    subprocess.run([sys.executable, "analyse.py", "--scores", "/tmp/scores_all.csv", "--out", "tables"], cwd=here, check=True)
