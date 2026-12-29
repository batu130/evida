"""Run methods on data sets of the blind test. One file per method, data set, repeat and fold; existing files are kept.

    python run.py --datasets heloc --groups classic --out results --jobs 4
    python run.py --datasets demo2 demo3 --groups evida classic --out trial --jobs 2      # test run without the blind sets
"""
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import argparse
import json
import multiprocessing
import re
import time
import traceback
from pathlib import Path

import numpy as np

from data import SITUATIONS, fold_data, folds, listed, load

slug = lambda s: re.sub(r"[^a-z0-9.]+", "-", s.lower())


def one(out, method, name, r, f, a, b, X, y):
    path = Path(out) / f"{slug(method)}__{name}__{r}{f}.npz"
    if path.exists():
        return
    from rivals import METHODS

    D, start = fold_data(X, y, name, r, f, a, b), time.time()
    try:
        P, info = METHODS[method](D)
        P = {k: np.asarray(P[k], np.float32) for k in SITUATIONS}
        assert all(np.isfinite(q).all() and q.shape == (len(D["y_test"]), D["K"]) for q in P.values())
        info = dict(method=method, dataset=name, repeat=r, fold=f, seconds=round(time.time() - start, 2), n_train=len(D["y"]), p=X.shape[1], settings=info)
        temporary = path.with_suffix(".part.npz")
        np.savez_compressed(temporary, y=D["y_test"].astype(np.int8), info=json.dumps(info, default=str), **P)
        temporary.rename(path)
        print(f"{method:22s} {name} {r}{f} {info['seconds']:.0f} s", flush=True)
    except Exception as e:
        path.with_suffix(".failed.txt").write_text(traceback.format_exc())
        print(f"FAILED {method} {name} {r}{f} {e!r}"[:300], flush=True)


def isolated(out, method, name, r, f, *rest, memory=14e9):
    """One fold in a process of its own: a crash of a compiled program, or a lack of memory, ends this fold only."""

    def child():
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (int(memory), int(memory)))
        one(out, method, name, r, f, *rest)

    p = multiprocessing.get_context("fork").Process(target=child)
    p.start()
    p.join()
    if p.exitcode:
        (Path(out) / f"{slug(method)}__{name}__{r}{f}.failed.txt").write_text(f"the process of this fold ended with code {p.exitcode}\n")
        print(f"FAILED {method} {name} {r}{f} process ended with code {p.exitcode}", flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    q.add_argument("--datasets", nargs="+", default=["all"])
    q.add_argument("--groups", nargs="+", default=["evida"])
    q.add_argument("--out", default="results")
    q.add_argument("--jobs", type=int, default=1)
    q.add_argument("--first", type=int, default=0, help="run only this many folds of every data set (0 = all)")
    q.add_argument("--folds", type=int, nargs="*", help="numbers of the folds to run, counted through all repeats (default: all)")
    q.add_argument("--isolate", action="store_true", help="every fold in a process of its own")
    q = q.parse_args()
    from joblib import Parallel, delayed

    from rivals import GROUPS

    Path(q.out).mkdir(parents=True, exist_ok=True)
    names = list(listed().index) if q.datasets == ["all"] else q.datasets
    for name in names:
        X, y = load(name)
        cuts = [c for i, c in enumerate(folds(y)) if not q.folds or i in q.folds][: q.first or None]
        todo = [(m, *c) for g in q.groups for m in GROUPS[g] for c in cuts]
        if q.isolate:
            for t in todo:
                isolated(q.out, *t[:1], name, *t[1:], X, y)
            continue
        Parallel(n_jobs=q.jobs)(delayed(one)(q.out, *t[:1], name, *t[1:], X, y) for t in todo)
