"""Packs the probabilities of the registered test into one file per method, which the branch blind-results keeps.

    python keep.py /tmp/results /tmp/probabilities      # /tmp/results/<run>/... holds the .npz files of the runs

Every file is a NumPy archive. Its arrays are named `<data set>__<repeat><fold>__<situation>`. Rows are the test rows of the fold in the
order of data.py, which also rebuilds their classes; columns are the classes 1, 2, ... (class 0 is one minus the others).
As in merge.py, the main run comes first, and the first result of a fold is kept. Every fold is scored again from the packed numbers.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analyse import COMPLETE, INCOMPLETE, KEY, score
from merge import RUNS
from run import slug

if __name__ == "__main__":
    source, target, here = Path(sys.argv[1]), Path(sys.argv[2]), Path(__file__).parent
    published = pd.concat([pd.read_csv(here / f) for f in ("scores.csv.gz", "scores_tabpfn35.csv.gz")]).set_index(["method"] + KEY)
    packed, rows = {}, []
    for f in [f for r in RUNS for f in sorted((source / str(r)).glob("**/*.npz"))]:
        z = np.load(f)
        info, y = json.loads(str(z["info"])), z["y"].astype(int)
        fold, arrays = f"{info['dataset']}__{info['repeat']}{info['fold']}", packed.setdefault(info["method"], {})
        if f"{fold}__{COMPLETE}" in arrays:
            continue
        for s in [COMPLETE] + INCOMPLETE:
            q = arrays[f"{fold}__{s}"] = z[s][:, 1:].astype(np.float32)
            again = score(np.column_stack([np.maximum(1 - q.astype(float).sum(1), 0), q]), y)
            old = published.loc[(info["method"], info["dataset"], info["repeat"], info["fold"], s)]
            rows.append(dict(method=info["method"], log_loss=abs(again["log_loss"] - old.log_loss), auc=abs(again["auc"] - old.auc)))
    D = pd.DataFrame(rows)
    print(D.groupby("method").agg(folds=("log_loss", lambda x: len(x) / 4), log_loss=("log_loss", "max"), auc=("auc", "max")).to_string())
    assert len(D) == len(published) and D.log_loss.max() < 0.001 and D.auc.max() < 0.001, (len(D), len(published))
    target.mkdir(parents=True, exist_ok=True)
    for method, arrays in packed.items():
        np.savez_compressed(target / f"{slug(method)}.npz", **arrays)
    (target / "README.md").write_text("# Probabilities of the registered test\n\n" + __doc__.split("\n\n")[2].strip() + "\n\n`tabpfn-3.5.npz` was obtained with weights that are licensed for non-commercial use only.\n")
