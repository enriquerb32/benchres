# Changelog

## 2.4.0

- New public function `cluster_robust_loss_delta(loss_a, loss_b, clusters)`: CR1 and CR2 (Bell–McCaffrey)
  inference for the paired difference of seed-mean per-case losses, for any metric that is a mean of per-case
  losses (squared error, log-loss, absolute error).
- `cluster_robust_brier_delta` is now a wrapper of `cluster_robust_loss_delta` with the squared loss; its output is
  unchanged (checked to 1e-12).
- `docs/protocol.md`: items 3 and 4 follow Table 1 of the paper (coarser clusters when simulated coverage is low,
  with the multiplicity rule stated in advance; more seeds do not reduce the test-sampling error the two models share).

## 2.3.0

- First release as a standalone package (published on TestPyPI only).
