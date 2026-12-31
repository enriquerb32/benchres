# Pre-analysis plan for a small benchmark with clustered test cases

Fill this in **before any test prediction is seen**, commit it, and deposit it where the timestamp is not under your
control (Zenodo, OSF). Every item is a decision that the reporting protocol ([protocol.md](protocol.md); Table 1 of
the paper) treats as substantive. The inferential items can be run with `python -m benchres.report`.

Date and deposit identifier: ______

## 1. Estimand
- Metric (e.g. ROC AUC, Brier score):
- Single run or mean over S seeds (S = ):
- Population of test cases (e.g. new years with the observed mix of sites; say whether this is meant to stand for real future periods):
- Conditioned on (training data, fitted models):

## 2. Statements and the interval that decides each
| Comparison | About the fitted models or about a training procedure? | Deciding interval |
|---|---|---|
| | | primary cluster interval / cluster × seed interval as well |

A claim about a training procedure concerns the seed mean of the selected setting, given the training and validation
data and the search.

## 3. Clusters and primary procedure
- Cluster unit and number of clusters:
- Primary procedure and its reference distribution (e.g. CR2 with Bell–McCaffrey degrees of freedom):
- Sensitivity analyses (e.g. clusters of consecutive periods, wild cluster bootstrap):
- Low-ratio diagnostic: the cluster/iid ratio at or below which the larger standard error is reported as a
  sensitivity check (e.g. the 5th percentile of the ratio simulated on the test design with independent cases):

## 4. Simulation check of the primary procedure
- Simulated forms of dependence (within and between clusters, serial correlation):
- True differences, replications, coverage band that counts as acceptable:
- This checks coverage under the simulated forms, not the dependence of the real data.

## 5. Families and multiplicity
- Primary families and correction (e.g. Holm); for claims that need several metrics, the correction is applied to
  the joint p-value of each comparison (the largest per-metric p-value when the estimates share a sign, 1 otherwise):
- Everything else is secondary and unadjusted.

## 6. Resolution
- MDE of each primary comparison from test size, prevalence, assumed AUC and correlation
  (`benchres.paired_mde_hanley_mcneil`), times the square root of the design effect,
  √(1 + ((1 + CV²) m̄ − 1) ρ), for clusters of mean size m̄ and coefficient of variation CV
  (`benchres.design_effect`). The design effect multiplies the variance, not the standard error; critical
  values are kept under that approximation. A decision with CR2 adds the factor (t₀.₉₇₅,ν + t₀.₈₀,ν)/2.80.
- State whether the MDE is adjusted for multiplicity and whether it refers to one metric or to the joint decision:
- Range of ρ considered and how the MDE changes across it (on the paper's external benchmark the a priori MDE was
  0.51–0.93 of the empirical one; one benchmark does not establish a general safety factor):
- Expected uncertainty of the MDE (few clusters):

## 7. Equivalence
- Smallest difference of interest and equivalence margin (chosen by relevance, not from the MDE):
- Whether equivalence tests are adjusted for multiplicity:

## 8. References and controls
- Base-rate reference (e.g. climatology), operational reference:
- For quantum models: classical controls at the circuit interface (matched linear map, Fourier surrogates with the
  circuit's spectrum, a full Fourier map, frozen circuit) and planted circuit signals (strengths, null), with a
  tuning budget for the planted labels:

## 9. Robustness rules
- Checks that turn a resolved difference into an exploratory one (omitted clusters, consecutive-period clusters,
  causal refits, ...), and whether verdicts are compared before or after the multiplicity correction:

## 10. Predictions
- Expected resolution and verdicts:
