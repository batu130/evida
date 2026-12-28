# Benchmarks

* `frozen/`: the two files of the algorithm as they were frozen on 23 December 2026.
* `first_study/`: 110 data sets collected for the paper, 45 of them unseen until the freeze.
* `blind/`: a registered test on 42 data sets of a suite made by others, with further rivals.

## first_study

`scores.csv.gz` holds one row per data set, outer fold, situation and method (log loss, AUC, accuracy, Matthews correlation). `scores_tabpfn35.csv.gz` holds those of TabPFN 3.5, whose license allows non-commercial use only. `datasets.csv` lists the data sets with their sources. `programs/` holds the programs as they were run; the comments of some of them are in Turkish. They expect the data files of the study and are kept for inspection. The same protocol, cleaned and with English comments, is in `blind/protocol.py`, `blind/rivals.py` and `blind/closest.py`.

Situations: `complete`; `random30`, `random60` and `conditional30`, in which features of the test persons are hidden; `training_incomplete`, in which 30% of the training values are hidden as well. TabPFN 3.5 was run on all folds with complete data and on the first fold with hidden features.
