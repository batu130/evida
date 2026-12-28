"""The compiled kernels, the NumPy kernels and the reference values stored with the paper's build give the same probabilities."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

CODE = """
import sys, warnings
import numpy as np
from sklearn.datasets import load_breast_cancer, load_iris, load_wine
import evida
out = {}
for name, D in (("breast_cancer", load_breast_cancer()), ("wine", load_wine()), ("iris", load_iris())):
    X = np.where(np.random.default_rng(0).random(D.data.shape) < 0.1, np.nan, D.data)
    out[name] = evida.EVIDA().fit(X[::2], D.target[::2]).predict_proba(X[1::2])[:40]
np.savez(sys.argv[1], backend=evida.BACKEND, **out)
"""


def run(folder, backend):
    path = Path(folder) / f"{backend or 'default'}.npz"
    subprocess.run([sys.executable, "-c", CODE, str(path)], check=True, env=dict(os.environ, EVIDA_BACKEND=backend))
    return np.load(path)


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    folder = tmp_path_factory.mktemp("backends")
    return run(folder, ""), run(folder, "numpy")


def test_backends_agree(results):
    default, fallback = results
    assert str(fallback["backend"]) == "numpy"
    for name in ("breast_cancer", "wine", "iris"):
        assert np.abs(default[name] - fallback[name]).max() < 1e-3


def test_reference(results):
    reference = json.loads((Path(__file__).parent / "reference.json").read_text())
    for name, P in reference.items():
        assert np.abs(results[0][name] - np.array(P)).max() < 1e-3
