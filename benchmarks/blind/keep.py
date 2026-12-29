"""Packs the probabilities of the registered test into one file per method, which the branch blind-results keeps.

    python keep.py /tmp/results /tmp/probabilities      # /tmp/results/<run>/... holds the .npz files of the runs

Every file is a NumPy archive. Its arrays are named `<data set>__<repeat><fold>__<situation>`. Rows are the test rows of the fold in the
order of data.py, which also rebuilds their classes; columns are the classes 0, 1, 2, ...
As in merge.py, the main run comes first, and the first result of a fold is kept. Every fold is scored again and compared with the
published scores.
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
    packed, rows = {}, []
    for f in [f for r in RUNS for f in sorted((source / str(r)).glob("**/*.npz"))]:
        z = np.load(f)
        info = json.loads(str(z["info"]))
        fold, arrays = f"{info['dataset']}__{info['repeat']}{info['fold']}", packed.setdefault(info["method"], {})
        if f"{fold}__{COMPLETE}" in arrays:
            continue
        for s in [COMPLETE] + INCOMPLETE:
            arrays[f"{fold}__{s}"] = z[s]
            rows.append(dict({k: info[k] for k in ("method", "dataset", "repeat", "fold")}, situation=s, **score(z[s], z["y"].astype(int))))
    index, measures = ["method"] + KEY, ["log_loss", "auc", "brier"]
    published = pd.concat([pd.read_csv(here / f) for f in ("scores.csv.gz", "scores_tabpfn35.csv.gz")]).set_index(index)
    D = published[measures].join(pd.DataFrame(rows).set_index(index)[measures], rsuffix="_again", how="outer")
    difference = pd.DataFrame({m: (D[m] - D[m + "_again"]).abs() for m in measures})
    table = difference.groupby("method").max()
    table.insert(0, "folds", D.log_loss_again.groupby("method").count() // 4)
    table.insert(1, "not in both", (D.log_loss.isna() | D.log_loss_again.isna()).groupby("method").sum())
    print(table.to_string())
    assert not table["not in both"].any() and difference.max().max() < 1e-6
    target.mkdir(parents=True, exist_ok=True)
    for method, arrays in packed.items():
        np.savez_compressed(target / f"{slug(method)}.npz", **arrays)
    (target / "README.md").write_text("# Probabilities of the registered test\n\n" + __doc__.split("\n\n")[2].strip() + "\n\n`tabpfn-3.5.npz` was obtained with weights that are licensed for non-commercial use only.\n")
