# Probabilities of the registered test

Every file is a NumPy archive. Its arrays are named `<data set>__<repeat><fold>__<situation>`. Rows are the test rows of the fold in the
order of data.py, which also rebuilds their classes; columns are the classes 0, 1, 2, ...
As in merge.py, the main run comes first, and the first result of a fold is kept. Every fold is scored again and compared with the
published scores.

`tabpfn-3.5.npz` was obtained with weights that are licensed for non-commercial use only.
