# Why the evidence is divided by n(S)

This note states what is proved about the sharing rule of EVIDA. The numerical checks are in `tests/test_theory.py`.

## Notation

`S` is the non-empty set of features known for a person. `E_j` is the evidence of feature `j`: the logarithm of the likelihood ratio of its value, when nothing else is known. `M_ij` is the slope of `E_i` on `E_j` within the classes, set to zero if negative, with `M_jj = 1`, and

    n_j(S) = sum of M_ij over i in S.

The *core rule* adds the evidence of the known features, each divided by its `n_j(S)`, to the logarithm of the class share. (The full model learns a weight `u_j` and a correction `d_jk` on top of it.)

## Theorem 1 (graded overlap)

Two classes; the features are Gaussian in each class with a common covariance matrix; `delta_j > 0` is the standardized difference of the class means of feature `j`, the features being oriented so that larger values speak for class 1; the correlations `rho_ij` of the oriented features in `S` within the classes are non-negative and their matrix `R` is positive definite. Let `K_ji = M_ij = rho_ij delta_i / delta_j`, `n = K 1`, `P = diag(1/n) K` and `b = 1/n`. Call two features linked if `rho_ij > 0`.

1. The Bayes rule on `S` adds the evidence `a_j E_j`, where the shares `a` solve `K a = 1`, that is, `P a = b`. The core rule uses the shares `b`.
2. `a - b = P^-1 (I - P) b`. The core rule is the Bayes rule on `S` if and only if `n_j(S)` is constant on every connected component of the graph of linked features.
3. `max|a - b| <= ||P^-1|| (1 - 1/max n) g`, where `||.||` is the largest absolute row sum and `g` is the largest difference of `1/n` between two linked features (0 if there are none).
4. `P` is similar to a symmetric positive definite matrix and its rows sum to one. The eigenvalues of `I - P` therefore lie in `[0, 1)`, and the partial sums `a^(L) = sum over l <= L of (I - P)^l b` converge to `a`. The core rule is the partial sum with `L = 0`.
5. The shares `b_j` lie in `(0, 1]` for every `S`. The shares of the Bayes rule can be negative, and so can the partial sums with `L >= 1`.
6. The expected log loss of the core rule on `S` exceeds that of the Bayes rule by at most `(a - b)' H (a - b) / 8` with `H = D (R + delta delta' / 4) D`, `D = diag(delta)`.

**Proof.** Let `z_j` be the oriented, standardized distance of `x_j` from the midpoint of the class means. Then `E_j = delta_j z_j`, and the slope of `E_i` on `E_j` within the classes is `rho_ij delta_i / delta_j`. The Bayes log odds are `log(pi_1/pi_0) + delta' R^-1 z = log(pi_1/pi_0) + sum a_j E_j` with `a = D^-1 R^-1 delta`. As `K = D^-1 R D`, `K a = D^-1 delta = 1`. This is (1); it is linear discriminant analysis on the known features. From `P a = b`, `a - b = P^-1 b - b = P^-1 (I - P) b`, which vanishes if and only if `P b = b`. `P` is a stochastic matrix with positive diagonal and `P_ji > 0` exactly for linked features, a symmetric relation, so it is irreducible on every connected component, where only constant vectors satisfy `P b = b` (all `n_j` are at least 1, so `P` exists). This is (2). The `j`-th entry of `(I - P) b` is `sum over i != j of P_ji (b_j - b_i)`; its absolute value is at most `(1 - 1/n_j) g`, since `P_jj = 1/n_j`. This gives (3). With `T = diag(n)^(1/2) D`, `T P T^-1 = diag(n)^(-1/2) R diag(n)^(-1/2)`, which is symmetric and positive definite; the largest eigenvalue of a stochastic matrix is 1. So the eigenvalues of `P` lie in `(0, 1]`, those of `I - P` in `[0, 1)`, and the Neumann series of `P^-1` converges. This is (4). `n_j >= 1` gives the first part of (5). For the second part take two features with `delta = (0.5, 1.5)` and `rho = 0.8`: `a = (-3.89, 2.04)` and `a^(1) = (-0.05, 0.89)`, while `b = (0.29, 0.79)`: for the Bayes rule the weaker finding speaks against its own direction. For (6), let `f*` and `f` be the log odds of the Bayes rule and of the core rule. The expected excess log loss is the expected Kullback-Leibler divergence between two Bernoulli distributions with log odds `f*` and `f`, a Bregman divergence of `log(1 + exp f)`, whose second derivative is at most 1/4; by Taylor's theorem it is at most `(f - f*)^2 / 8` for every person. The logarithm of the class shares cancels in `f - f* = sum (b_j - a_j) E_j`. As `z` is measured from the midpoint, its mean is `delta / 2` or `-delta / 2`, so `E(z z') = R + delta delta' / 4` in both classes and for all class shares. QED

A person for whom fewer features are known is a person with another `S`. The theorem holds for every `S` with the same tables and the same matrix `M`; nothing is fitted again.

## Proposition 2 (repeats, any distribution)

Any number of classes, any distributions. Let the features fall into groups that are independent of each other within the classes, and let every feature of a group determine the others with probability one (the same finding recorded twice, in other units or by another name). Then the core rule is the Bayes rule for every non-empty `S`.

**Proof.** Features that determine each other have the same likelihood ratio, so within a group the evidence is identical and `M_ij = 1`; between groups the evidence is independent within the classes, so `M_ij = 0`. Hence `n_j(S)` is the number of known features of the group of `j`, and the evidence of a group with at least one known feature is counted exactly once. It is the evidence of all known features of the group together, since each determines the others. The logarithms of the likelihood ratios of independent groups add up. QED

## Proposition 3 (missing features)

For every non-empty `S`: `1 <= n_j(S) < infinity`; `n_j(S)` does not decrease when features are added to `S`; and `n_j({j}) = 1`, so a feature that is known alone counts in full.

## What is not claimed

The statements hold for the exact evidence and the exact slopes. Real evidence is not Gaussian, both are estimated from data, and the full model learns weights and corrections. The theorem says what the division by `n_j(S)` approximates, when it is exact, and how wrong it can be; the experiments of the paper say how it does on data.
