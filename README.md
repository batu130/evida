# EVIDA

**EVI**dence with **D**ependence **A**djustment: an inherently interpretable classifier for tables with missing values.

EVIDA answers three questions about a person from one model:

* **How likely is each class?** Two or more classes, probabilities rather than labels.
* **Why?** Every feature is shown with its *effect alone*, that is, what the model would say if only this feature were known. What features tell together, because they repeat or complete each other, is a separate number, the *joint correction*. The effects and corrections add up to the probability. There is no second model that explains the first.
* **What if values are missing?** Unknown features are left out and the overlap is computed again from those that are known. Nothing is imputed, and no other model is needed.

There is nothing to set. Training is convex, takes seconds on one CPU core for tables of some thousand rows, and gives the same result every time.

## Install

    pip install git+https://github.com/batu130/evida

A C compiler is used if there is one; without it, slower NumPy kernels do the same work. Python 3.10 or later.

## Use

```python
from evida import EVIDA

model = EVIDA().fit(X, y)              # X: DataFrame or array, missing values as NaN or None; names or numbers
model.predict_proba(X_new)             # one column per class, in the order of model.classes_
print(model.report(X_new.iloc[[0]]))   # one prediction, taken apart (lang="tr" for Turkish)
model.explain(X_new.iloc[[0]])         # the same as tables
model.evidence_table("age")            # the table behind a feature: its effect alone, value by value
model.overlap()                        # how much of the evidence of a feature another one repeats
```

It follows the conventions of scikit-learn. `examples/quickstart.py` prints this report for an invented patient:

```
Class: event
Probability before anything is known: 25.8%

  Feature                 Value  Probability if only this is known  Effect alone  Joint correction
  creatinine               1.75                              64.9%           +24                -5
  urea                    62.98                              47.8%           +14                -5
  age                     70.74                              40.4%           +10                +0
  ward               cardiology                              35.0%            +6                +0
  ejection_fraction        41.7                              23.3%            -2                +1
  TOTAL                                                                      +43                  

Probability: 87.1%
Reading: +10 points double the odds of the class, -10 points halve them.
```

Creatinine and urea say nearly the same thing. Each is shown with its full effect; the joint correction takes away what would be counted twice. When the blood test is missing, the effects of the other lines stay as they are.

## When to use it, and when not

It is meant for tables with up to a few thousand rows and up to some hundred features, two to about ten classes, where a person has to understand and defend the probability and where values are often missing.

* **Accuracy.** In the first study (110 data sets, up to 2,400 training rows) its mean log loss was the second lowest of 17 methods, after TabPFN 3.5. The typical gains over tuned boosting were small, about 1% with complete data and 1.5 to 2.5% when features of the new person were missing. In a second test, [registered before it was run](benchmarks/blind/PROTOCOL.md), on 42 data sets of an independent suite, it was better than all 11 tuned rivals when features were missing (by 1 to 7%). With complete data it was not shown to be as accurate as XGBoost, LightGBM, CatBoost, EBM and RealMLP (0.3 to 1.2% behind), and TabPFN 3.5 was clearly better. [All results](benchmarks/blind/RESULTS.md).
* **Larger tables.** The gains are clearest below about 1,000 training rows. Above about 10,000, boosted trees are more accurate.
* **Nominal features** enter as 0/1 columns. Where most features are nominal, boosted trees did better.
* **Rules over three or more features** ("exactly two of these five") cannot be represented.
* **Other habits of measurement.** If a test was ordered mostly for sick patients, having been measured is itself evidence. In a hospital that tests everybody, the probabilities then shift. The report warns about such features. In an external validation on heart disease data EVIDA was among the worst for this reason.
* **Not a medical device.** The program is for research. It is not approved for clinical use.

## How it works

The score of class *k* is the logarithm of its share in the training data plus, for every known feature *j*, `u_j E_jk / n_j(S) + d_jk n_j(S) / n_j(P)`. `E` is the evidence of the feature alone (a smoothed logarithm of a likelihood ratio), `n_j(S)` counts how often this evidence is present among the known features `S`, and `d` is a correction learned from what is left over. [`docs/theory.md`](docs/theory.md) shows when the division by `n_j(S)` is exactly the Bayes rule and how wrong it can be otherwise.

## What is in this repository

| Folder | Content |
|---|---|
| `evida/` | the package; `_model.py` and `_core.c` are the algorithm, frozen on 23 December 2026 |
| `benchmarks/frozen/` | the frozen files with which all experiments were run; a test checks that the package computes the same |
| `benchmarks/first_study/` | scores of all methods on 110 data sets, and the programs as run |
| `benchmarks/blind/` | protocol, programs and results of the registered test on an independent suite |
| `docs/theory.md` | the statements about the sharing rule, with proofs |
| `tests/` | `python -m pytest` |

## Cite

Akben, S. B. (2026). *EVIDA: EVIdence with Dependence Adjustment* [software]. A paper is in preparation. See `CITATION.cff`.

## License

Apache License 2.0. You may use, change and pass on the program, also commercially, if you keep the notices. It comes without any warranty. The scores of TabPFN 3.5 (`scores_tabpfn35.csv.gz` in both benchmark folders) are not under this license: they were obtained with weights that are licensed for non-commercial use only.
