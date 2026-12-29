# Protocol of the blind test

Version 1, written before any method was run on any of the 42 data sets. The registration is the public tag `blind-protocol-v1`, which contains this file, the programs in this folder and `datasets.csv`, and its copy at Zenodo. Both carry dates that the author cannot change. Results are reported whatever they are. Changes after the registration are listed at the end with date and reason.

## 1. Question

EVIDA was frozen on 23 December 2026 (`benchmarks/frozen`, SHA-256 `030201de…` and `e8ebc563…`) and compared with 18 rivals on 110 data sets. The outcomes of 45 of these sets had not been seen during development, but all 110 had been collected by the author's side. This test uses data sets that others chose, adds rivals that were missing, and fixes the margin for "not less accurate" beforehand.

- **H1 (complete persons).** With complete data, the log loss of EVIDA is typically not more than 1.5% above that of each tuned rival.
- **H2 (incomplete persons).** When features of the new person are missing, the log loss of EVIDA, which is fitted once, is lower than that of each rival, although the rivals are retrained for this situation.
- **Secondary.** Further terms of the series of which the sharing rule 1/n is the first (Theorem 1 of the paper) do not lower the log loss.

## 2. Data sets

The source is BeyondArena (Purucker et al., NeurIPS 2026, arXiv 2606.30410), a suite of 142 data sets that its authors selected by hand from 1,128 candidates. The data are read from the public repository of the suite at revision `2ecfe882ccfb814fc27c4de10a64ceefd5d7655c`; they are not redistributed here. `select_datasets.py` applies the following rule to the published description of the suite, without opening the data. The number of sets left is given after each step:

1. classification (98);
2. the suite treats the rows as independent, that is, uses a random split (77);
3. two to five classes (71);
4. at most 200 features (58), because an explanation with hundreds of lines is not readable, the scan of pairs grows with the square of the number of features, and the first study went up to 168;
5. not used before (42): 16 sets had served in the development of EVIDA or in the first study. They are named with the reason in `select_datasets.py`. Names, sources, numbers of rows and features and classes were compared.

Every set that passes the rule is in the test; none was added or removed by hand, and the rule does not ask how difficult, large or imbalanced a set is. The result is `datasets.csv` (42 sets, 12 of them medical, 35 with two classes). EVIDA has not been run on any of them. The author had used two of them in published work with other methods: `gallstone_disease` (doi:10.1080/10255842.2026.2714840) and `regensburg_pediatric_appendicitis` (doi:10.1007/s44411-026-00901-x). The primary analyses are repeated without them.

**Cleaning** (`data.py`). Free text and dates are dropped. A set with more than 3,750 rows enters with a stratified random sample of 3,750 rows (seed 2026), so that at most 3,000 rows are used for training, the range for which EVIDA is meant. The sample keeps the shares of the classes. The test therefore says nothing about larger tables; in the first study boosting was ahead of EVIDA from about 10,000 training rows on. Columns without variation are dropped. Missing values stay missing.

**Nominal features.** Methods with their own treatment of nominal features (XGBoost, LightGBM, CatBoost, EBM, RealMLP, DNAMite, TabICL, TabPFN) receive them as such, with all levels. The others receive one 0/1 column per level: levels with at least 10 training rows, at most the 30 most frequent ones (`evida.Indicators`). So each rival gets the form that its authors intend; where rare levels carry information, the short list costs EVIDA and the methods treated like it.

## 3. Folds, situations and masks

Stratified five-fold cross-validation, repeated three times for sets with fewer than 1,000 rows. All methods see the same rows and the same masks; a hidden feature is hidden with all its 0/1 columns.

- *complete*: the test persons as published;
- *random30*, *random60*: every value of a test person is hidden independently with probability 0.3 or 0.6 (a person who would lose all known values keeps one);
- *conditional30*: one feature, drawn at random, stays visible; the probability of being hidden rises with the rank of the person on it (mean about 0.3).

EVIDA is fitted once, to the training rows as published. The rivals are fitted twice: to the training rows, for complete persons, and to the training rows plus two masked copies of them (30% and 60% hidden), for incomplete persons.

## 4. Methods

**Tuning.** Grid search in three inner folds for log loss; the copies of a row share a fold; with masked copies, a setting is judged on the copies only. One temperature is then learned from the out-of-fold predictions of the chosen setting, and the model is refitted to all training rows. EVIDA receives no setting and no temperature. The grids are in `rivals.py`. Numbers of settings tried: logistic regression 6, GAM 8, random forest 6, XGBoost, LightGBM and CatBoost 12 each, EBM 2, FlagGAM 4, weighted naive Bayes 16, NeuMiss 8, RealMLP 6, M-GAM 13, DNAMite 4.

**Tuned rivals (primary comparisons, 11).** Logistic regression and cubic-spline GAM (iterative regression imputation with missingness indicators), random forest, XGBoost, LightGBM, CatBoost, EBM, FlagGAM, weighted naive Bayes after WANBIA-CLL, NeuMiss and RealMLP. HistGradientBoosting and extra trees, close relatives of LightGBM and random forest that did not lead in the first study, are left out, as are the SVM, the single tree and Gaussian naive Bayes, which were clearly behind.

**NeuMiss.** The published block with shared weights followed by a multilayer perceptron (Le Morvan et al., 2020 and 2021), used for regression by its authors. This is our adaptation to classification, not a program of its authors: one output per class with softmax and cross-entropy; numbers as normal scores; the masked copies as for all rivals; early stopping on held-out rows; depth 3 or 10, one hidden layer of 64 or two of 128 units, two learning rates; the final model is the average of five starts; one temperature.

**RealMLP.** The authors' package with its tuned defaults or one of five draws from the authors' search space, without label smoothing, best epoch by cross-entropy; the final model is the average of five starts; medians and indicators for missing numbers.

**Two-class rivals (secondary).** M-GAM (authors' solver) and DNAMite (authors' package) are run on the sets with two classes. M-GAM is left out where its 0/1 design would need more than 9 GB.

**Pretrained models (secondary).** TabICL v2 and TabPFN 3.5 (main weights `tabpfn-v3.5-20260909`), without tuning. For incomplete persons their context holds every training row once, a random third each as published, with 30% and with 60% hidden.

**Higher orders (secondary).** EVIDA with one, two and six further terms of the series.

**Failures.** A fold in which a method fails, or does not finish within the six hours of a job of the public runner (after one resumed attempt), is left out of the comparison with this method only; all other comparisons keep it. The numbers of missing folds are reported. If a method lacks more than 5% of its folds, its comparison is given a second time with the missing scores replaced by those of random forest on the same folds.

## 5. Analysis

The measure is log loss (probabilities clipped at 1e-6), averaged over the folds of a set. The unit of all tests is the data set.

- **Primary A (H1).** For each of the 11 tuned rivals, d = log(loss of EVIDA / loss of the rival) with complete data. One-sided Wilcoxon signed-rank test of d − log(1.015); EVIDA is called *not less accurate* than the rival if the Holm-adjusted p (11 tests) is below 0.025.
- **Primary B (H2).** The same d for the mean log loss of the three incomplete situations. Two-sided Wilcoxon test; EVIDA is called *better* if d is typically negative and the Holm-adjusted p (11 tests) is below 0.05.
- **Size.** Hodges-Lehmann estimate with 95% confidence interval, as a percentage. Mean losses below 0.001 are set to 0.001 before ratios are formed.
- **Secondary.** The two-class rivals, the pretrained models and the higher orders with the same estimates; each incomplete situation alone; the medical sets alone; the primary comparisons without the two sets that the author had used; AUC, Brier score, accuracy and calibration slope. No claim of superiority or equivalence will be based on these analyses alone.

**Margin.** In the first study, the typical log loss of tuned XGBoost was 3.0% above that of TabPFN 3.5 with complete data (Hodges-Lehmann estimate, 110 sets, 95% CI 1.9 to 5.2). The field regards this step, from tuned boosting to a foundation model, as progress. The margin is half of it, 1.5%.

**Expected power.** If the differences of the first study hold, 41 sets drawn from its results (one fewer than registered) give a power of at least 0.99 for each comparison of family A (without correction) and of 0.81 to 0.96 for each comparison of family B (Bonferroni level 0.05/11), estimated from 400 draws for the eight rivals common to both studies. This is optimistic for H1: in the first study LightGBM and XGBoost had drawn level with EVIDA near 3,000 training rows, and 24 of the 42 sets will have 3,000 training rows.

**What follows from the result.** The paper reports both families in full. H1 or H2 is claimed only for the rivals for which its criterion is met; if a criterion is missed, the abstract says so.

## 6. Computing

Public GitHub runners (4 CPU cores, one core per fit); the workflow is `.github/workflows/blind.yml`. Before the blind sets are opened, the same workflow runs on two demonstration tables made from scikit-learn data and, for one fold, on the 16 sets of the suite that had been used before (`used.csv`), to check the programs on the file format of the suite. The loading of the 42 sets is checked beforehand as well (`python data.py`); this prints only their sizes. TabPFN 3.5 may be run by the author on another machine, because its weights are licensed to the user. Its outputs are kept in a separate file, because its licence does not allow commercial use. The raw probabilities of all methods are kept.

## 7. Changes

The registered text is that of the tag `blind-protocol-v1`. The changes below were made before any score of the 42 sets had been looked at.

1. *29 December 2026, memory.* The runner has 16 GB. Jobs that lost their machine because the memory ran out (M-GAM and TabICL on tables with about 170 features) are run again with one fold at a time instead of four, and TabICL processes the eight members of its ensemble one by one when the training table has more than 200,000 cells. This changes the memory needed, not the models: in a test, both ways of running TabICL gave identical predictions. As registered, M-GAM stays left out where its design would need more than 9 GB.
2. *29 December 2026, lost folds.* EBM reached the limit of six hours on `amazon_employee_access` and `sdss_17` with 3 and 1 of 5 folds done. M-GAM lost its jobs on `drug_induced_autoimmunity_prediction`, `polish_companies_bankruptcy` and `taiwanese_bankruptcy_prediction` for lack of memory, and on `gallstone_disease` and `regensburg_pediatric_appendicitis` because its program crashed. In the one resumed attempt, EBM fits its bags on four cores and M-GAM runs every fold in a process of its own, so that a crash costs one fold only. This does not change the models: EBM gave identical models with one and with two cores in a test, and the four folds of EBM that were run both ways have the same scores except for one fold of `sdss_17`, whose log loss differs by less than 0.0002. M-GAM had failed twice on `aps_failure` and `wids_diabetes_mellitus` and was not tried again there.
