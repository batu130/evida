# Results of the registered test

Registered on 28 December 2026 (tag `blind-protocol-v1`, https://doi.org/10.5281/zenodo.25730480), run on 28 and 29 December 2026 on 42 data sets. The hypotheses and tests are those of [PROTOCOL.md](PROTOCOL.md); two changes for memory and time, made before any score had been read, are listed there in Section 7.

The numbers are typical differences in log loss between EVIDA and the rival (Hodges-Lehmann estimate with 95% confidence interval). **Below zero, EVIDA is better.**

## Registered comparisons

| Rival | Complete data, % | Wins–losses | Holm p | H1 | Features missing, % | Wins–losses | Holm p | H2 |
|---|---|---|---|---|---|---|---|---|
| Logistic regression | −9.2 (−13.5 to −4.2) | 35–7 | <0.001 | met | −4.6 (−8.9 to −2.6) | 35–7 | <0.001 | met |
| GAM | −3.3 (−6.7 to −1.6) | 33–9 | <0.001 | met | −2.3 (−4.0 to −1.1) | 32–10 | 0.001 | met |
| Random forest | −1.4 (−3.5 to +0.6) | 23–19 | 0.013 | met | −2.8 (−4.2 to −1.5) | 30–12 | 0.001 | met |
| XGBoost | +1.2 (0.0 to +3.7) | 15–27 | 0.732 | not met | −1.1 (−2.2 to 0.0) | 26–16 | 0.045 | met |
| LightGBM | +0.6 (−0.6 to +2.7) | 18–24 | 0.447 | not met | −1.4 (−2.6 to −0.4) | 30–12 | 0.025 | met |
| CatBoost | +1.1 (+0.1 to +3.2) | 13–29 | 0.732 | not met | −2.0 (−3.6 to −0.5) | 31–11 | 0.012 | met |
| EBM | +0.3 (−0.8 to +2.6) | 21–21 | 0.447 | not met | −2.1 (−3.0 to −1.1) | 32–10 | 0.001 | met |
| FlagGAM | −8.7 (−13.3 to −4.9) | 39–3 | <0.001 | met | −7.1 (−9.5 to −4.8) | 39–3 | <0.001 | met |
| Weighted naive Bayes | −11.9 (−19.5 to −6.9) | 41–1 | <0.001 | met | −7.0 (−9.1 to −4.4) | 40–2 | <0.001 | met |
| NeuMiss | −2.4 (−4.8 to −0.5) | 29–13 | 0.003 | met | −4.5 (−6.3 to −2.5) | 38–4 | <0.001 | met |
| RealMLP | +0.3 (−1.3 to +3.6) | 22–20 | 0.732 | not met | −2.3 (−4.0 to −0.8) | 30–12 | 0.007 | met |

* **H1, complete data** (not less accurate by the margin of 1.5%, one-sided, Holm p < 0.025): met for six of the 11 rivals, not met for XGBoost, LightGBM, CatBoost, EBM and RealMLP.
* **H2, features missing** (mean of the three situations, two-sided, Holm p < 0.05): met for all 11 rivals. Without the two sets that the author had used in earlier work, the differences from XGBoost and LightGBM are no longer significant (Holm p = 0.09 and 0.06).

## Secondary comparisons, without claims

| Method | Sets | Complete data, % | Wins–losses | Features missing, % | Wins–losses |
|---|---|---|---|---|---|
| M-GAM | 31 | −9.7 (−14.3 to −4.2) | 30–1 | −6.3 (−10.9 to −3.6) | 29–2 |
| DNAMite | 35 | −5.3 (−11.8 to −2.2) | 32–3 | −4.5 (−7.1 to −2.8) | 33–2 |
| TabICLv2 | 42 | +8.9 (+4.8 to +17.8) | 3–39 | −1.2 (−2.2 to −0.3) | 30–12 |
| TabPFN 3.5 | 42 | +12.0 (+6.6 to +20.5) | 1–41 | +5.9 (+3.7 to +10.3) | 1–41 |
| EVIDA with 1 more term of the series | 42 | −0.2 (−0.4 to −0.1) | 28–14 | 0.0 (−0.2 to +0.1) | 23–19 |
| EVIDA with 2 more terms | 42 | −0.4 (−0.8 to −0.2) | 28–14 | −0.1 (−0.3 to +0.1) | 23–19 |
| EVIDA with 6 more terms | 42 | −1.0 (−1.9 to −0.6) | 33–9 | −0.6 (−1.1 to −0.3) | 32–10 |

M-GAM and DNAMite were run on the two-class sets. M-GAM finished 211 of 235 folds; with the scores of random forest in the missing folds, the differences are −7.8% and −5.7%. All other methods finished all folds.

## Files

`merge.py` puts the scores of the five runs together (branch `blind-results`): `scores.csv.gz`, and `scores_tabpfn35.csv.gz` for TabPFN 3.5, whose weights are licensed for non-commercial use only. `tables/` holds all registered tables. The folder `probabilities` on the branch `blind-results` keeps the probabilities of every method for every test row, packed by `keep.py`.
