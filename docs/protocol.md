# Reporting protocol for benchmarks with grouped test cases

Full wording of the ten items summarized in Table 1 of the paper. Items 1, 2, 4 and 10 need only the test
predictions and are implemented in `benchres`; item 3 needs only the layout of the test set
(`calibrate_design`); item 5 also needs validation predictions; items 6-8 concern how models and labels are built.
The choices in items 1-3, 7, 9 and 10 (whether a within-site metric is co-primary) should be written down before
the analysis
([pre-analysis plan template](pre_analysis_plan_template.md)).

1. **Say what is estimated, and fix one interval method in advance.** State whether the result refers to a single
   training run or to an average over seeds, and to which new test cases it should generalize (in the paper, new
   years with the observed mix of stations, not real future years). Before the analysis, choose one method for the confidence interval that allows for
   correlated errors within a cluster (a group of related cases, such as a site or a year) (in the paper, CR2,
   a cluster-robust method, with calendar years as clusters). Report the usual interval that assumes independent cases (DeLong) alongside it, and explain any large
   discrepancy (see also the DeLong floor under "Checks that never resolve a difference").

2. **Report how small a difference the test set could detect.** Give the minimum detectable difference (MDE): the
   smallest true difference that the comparison would detect in 80 % of similar test sets, at the significance level
   used, stating whether that level is adjusted for multiple testing (in the paper the MDEs are per metric and
   unadjusted, so they describe each metric, not the power of the final two-metric decision; `calibrate_design`
   reports that power as `resolved_both` when strata are given). It describes the
   sensitivity of the test set, not a value an observed difference must exceed. When computed from the observed
   standard error it re-expresses the interval width and should not be used to plan the next study. With few
   clusters, report its uncertainty. When planning a new benchmark, size the test set for the smallest difference that
   would matter, inflate the estimate for clustering with unequal cluster sizes (the design effect), and use a
   conservative within-cluster correlation, checking how the MDE changes across its plausible range: in the paper's
   tests, planning estimates that corrected for clustering were 0.51-0.93 of the empirical MDE, and a factor of two
   covered that shortfall on that one benchmark only.

3. **Check the interval method by simulation.** Before relying on an interval method, simulate test sets with the same
   size and clusters as the study under several plausible forms of dependence, with known true differences, and keep a
   method whose 95 % intervals contain the true difference in about 95 % of them. This checks coverage under the
   simulated forms of dependence; cluster sizes alone do not identify the dependence of the real data, so the check is
   a stress test of the design, not a proof of coverage. The default scenarios of `calibrate_design` span no
   dependence to strong dependence: shifts of the base rate and of both scorers' scores with standard deviation 0.3
   per cluster, a scorer-specific shift of 0.15 and a cluster x stratum shift of 0.25 (both scaled by the correlation
   between the scorers), and AR(1) dependence of 0.5 between ordered clusters. All of them are normal. With
   `skewed=True` one more scenario lets a few clusters favor one scorer strongly (a margin effect with the skewness of
   an exponential variable); it is off by default, so results of earlier versions do not change. The t interval of CR2
   then misses mostly on one side. At the default strength of 0.15 the loss of coverage is small, and it grows with
   `tau_margin` and with fewer clusters: on 19 clusters, a cluster/iid ratio of about 1.5 gave 0.944-0.947 and one of
   about 2.4 gave 0.919-0.932. Set the strength from the plausible ratio, as explained next. A study can pass its own
   `Scenario` values. Choose them so that the simulated cluster/iid ratio (about `mean_se_cr2 / mean_se_delong`)
   reaches the upper end of the plausible range from historical or pilot data, not only the ratio observed on the test
   set, which with few clusters is uncertain by a factor of about two. If no method does, report the best one with its
   simulated coverage and treat its verdicts as exploratory. For a confirmatory analysis, take the base rates and the
   dependence from training, validation or historical data and fix them, with the cluster level, before the test
   labels are read; a calibration that uses the test labels (as the example of the paper does) is a diagnostic, and
   its results are exploratory. The threshold of 0.93 is a tolerance chosen by the authors, not one derived from the
   Monte Carlo error; report the number of simulated test sets and the Monte Carlo standard error. Within two standard
   errors of 0.93, repeat once with more test sets; if the coverage is still as close, call it borderline. If coverage
   falls below 0.93 under any plausible form of dependence, treat the verdicts as exploratory and repeat them with
   coarser clusters, such as blocks of consecutive or neighboring clusters; state in advance whether these verdicts
   are compared before or after the multiple-testing correction. Coarser clusters are not a validated remedy: in the
   paper's simulations, four-week blocks brought the EUPPBench weeks back to about 0.93 only under moderate
   dependence, and with 19 years, two-year blocks raised coverage only from 0.908 to 0.915 when correlated years
   combined with year x station effects. Apply multiple-testing corrections to its p-values; when a claim needs several
   metrics, apply the correction to their joint p-value (the largest of them when the estimates share a sign).

4. **Separate seed variation from test-set variation.** Report how much results vary across training seeds
   separately from the uncertainty due to the choice of test cases. Claim that a training procedure is better only
   when an interval that includes both seed and test-sampling variance excludes zero (e.g. CR2 with the seed variance
   added). Such a claim concerns the seed mean of the selected setting, given the training and validation data and
   the search; it does not cover another training set or a repeated search. More seeds reduce the seed variation,
   not the test-sampling error that the two models share.

5. **Compare against a simple reference.** Include a reference that predicts only the base rate (in the paper, a
   month-by-station climatology), scored with a proper scoring rule such as the Brier score. Recalibrate the
   probabilities of models and reference on held-out data before comparing them. Where an operational forecast
   exists, test whether the model adds anything to it.

6. **Give every model equal tuning conditions.** Train all models on the same rows and tune each with a declared search of
   the same size, or state any difference and quantify it where possible. An equal number of trials does not by
   itself equalize search effort. Run all models in one fixed software environment.

7. **Test a component by replacing only that component.** When a gain is credited to one part of a model, compare
   the model with versions in which only that part is replaced by simpler or classical alternatives (controls). Then
   add synthetic signals of known strength, artificial labels that the component can represent, plus a case with no
   signal, and check
   which controls the test set can tell apart. For a quantum circuit that receives a few inputs, the controls are a
   linear map of the same size, maps built from the same frequencies as the circuit (including products across
   inputs), a map that can represent every function the circuit computes, and the circuit with its weights frozen. A
   gain is credited to the circuit only if it is resolved above every one of these controls after multiple-testing
   correction.

8. **Build labels from the target alone (if labels are derived).** Define each label from the target variable only,
   with an explicit rule for incomplete records, so that missing predictor data cannot change which cases are
   positive.

9. **Fix what "equivalent" means in advance.** Before seeing the results, choose how large a difference would matter
   scientifically (the equivalence margin), independently of the MDE. State it relative to the skill above chance
   (AUC - 0.5) or to the remaining error (1 - AUC): the same absolute margin weighs more near an AUC of 1 (in the
   paper, +-0.01 is 5-6 % of the skill above chance in the precipitation benchmark, but a third to a half of the
   remaining error in EUPPBench). Claim that two models are equivalent only if
   two one-sided tests place the difference inside this margin (at the 5 % level, the 90 % interval lies within it);
   if the interval extends beyond the margin, equivalence is not shown; this is not a sign of equal performance.

10. **Do not reward recognizing sites (if sites differ in base rate).** When one threshold defines the positive
    class at sites with different base rates, a pooled metric partly rewards a model for recognizing which site a
    case comes from. Also report a metric computed within each site (in the paper, the within-station AUC), as
    co-primary.

## Checks that never resolve a difference

Only the primary decision resolves a difference: the cluster-robust intervals of every co-primary metric exclude
zero with the same sign, and, within a family declared in advance, their joint p-value passes Holm. Every other
quantity is a check. It can mark a verdict as exploratory or restrict it to the trained models, never resolve one:

- **DeLong interval** (independent cases): reported for reference.
- **Interval with seed variance** (item 4): needed for a claim about a training procedure.
- **Blocks of consecutive clusters** (item 3): verdicts that change are exploratory.
- **DeLong floor**: if the cluster-robust standard error comes out much smaller than the independent one (in the
  paper, a cluster/iid ratio of 0.71 or less, the 5th percentile of the ratio in simulations of the same test set
  with independent cases; `calibrate_design` reports it as `ratio_q05`), repeat the test with the larger of the two.
  This is a diagnostic, not a validated replacement: a low ratio can be legitimate, and the independent-case error
  can also be too small under dependence.
- **Equivalence test** (item 9): a separate claim, that a difference is negligible.
- **MDE** (item 2): describes the test set.
