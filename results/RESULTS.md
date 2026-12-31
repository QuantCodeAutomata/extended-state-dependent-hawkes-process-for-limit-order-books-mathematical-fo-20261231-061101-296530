# Results

Replication of Akitoshi Kimura (2026), *Extended State-dependent Hawkes Process for Limit
Order Books: Mathematical Foundation and the Reproduction of Volatility Signature Plots*,
[arXiv:2604.23961v4](https://arxiv.org/abs/2604.23961) [stat.AP].

The data are US American depositary receipts, not the Tokyo stocks of the paper (see
Deviations). Verdicts: *reproduced* within 10% with the same sign, *not reproduced* for
another sign, a difference above 50%, a spectral radius on the other side of one, or a
qualitative statement that does not hold; otherwise *partially reproduced*.

## KKT-Separable Maximum Likelihood Estimation of ExsdHawkes on MUFG and State-Dependent Spectral Radius Analysis

Sample: 2020-10-01 to 2020-12-31, 64 sessions, 123669 events in
the estimation window. The share of time in x=2+ is 0.0189%.

| quantity | replicated | paper (Table 1) | verdict |
|---|---|---|---|
| rho(1) | 0.8204 | 0.8632 | reproduced |
| rho(2+) | 42.19 | 1.2978 | not reproduced |
| rho_global | 0.8207 | 0.8993 | reproduced |

rho(2+) is above one, as in the paper, but its size is set by the ALS and ALB offspring
kernels: without them it is 1.317, and counting only offspring realized inside
admissible time it is 1.582. It depends strongly on the bound of alpha/beta and on the
event threshold (`exp1_radius_sensitivity.csv`):

| min_events | max_branching | rho_1 | rho_2+ | rho_global |
|---|---|---|---|---|
| 1 | 50 | 0.8204 | 42.19 | 0.8207 |
| 100 | 50 | 0.817 | 2.021 | 0.8172 |
| 1 | 5 | 0.8187 | 6.886 | 0.8188 |
| 1 | 500 | 0.8198 | 115.3 | 0.8201 |

Marking the parent by the state it leaves behind (literal reading of eq. 9) gives
rho(1) = 41.69, rho(2+) = 1.558, rho_global = 41.68.

Highlighted branching ratios:

| state | parent | excited | replicated | paper (Figure 3) | verdict |
|---|---|---|---|---|---|
| x=1 | AMS | NLS | 2.128 | 4.6 | not reproduced |
| x=1 | AMB | NLB | 4.345 | 4.88 | partially reproduced |
| x=2+ | AMS | NCB | 0 | 3.65 | not reproduced |
| x=2+ | MLS | NCB | 0 | 4.88 | not reproduced |
| x=2+ | ACB | NLB | 0 | 2.95 | not reproduced |
| x=2+ | NMB | NLB | 0 | 2.42 | not reproduced |

AMS, MLS and ACB never arrive in state x=2+ in this sample (`exp1_transition_comparison.csv`),
so their rows of K(2+) are zero. The cause of the other differences was not identified.

Transition probabilities (Figure 4): 26 of 28 entries are reproduced. The two
others are MLS and MLB from x=2+ (paper 98%), which have no observation in that state. ALS
and ALB are never observed at x=1, and AMS, AMB, ACS and ACB always move x=1 to x=2+
(`exp1_boundary_checks.csv`).

## Ensemble Monte Carlo Simulation and Volatility Signature Plot (MUFG)

50 paths per model, each covering all 64 sessions. Curves: `exp2_signature.csv`,
`exp2_signature_models.png`, `exp2_signature_band.png`.

Figure 2:

| curve | tau (s) | replicated (1e-9) | paper (1e-9) | verdict |
|---|---|---|---|---|
| Real data | 0.0001 | 7.168 | 8.1 | partially reproduced |
| Real data | 0.001 | 7.615 | 8.1 | reproduced |
| Real data | 0.01 | 7.543 | 8.0 | reproduced |
| Real data | 0.1 | 7.13 | 7.5 | reproduced |
| Real data | 1 | 6.471 | 6.3 | reproduced |
| Real data | 5 | 6.316 | 5.8 | reproduced |
| ExsdHawkes mean - SD | 0.0001 | 6.982 | 7.2 | reproduced |
| ExsdHawkes mean | 0.0001 | 7.391 | 8.0 | reproduced |
| ExsdHawkes mean + SD | 0.0001 | 7.799 | 8.8 | partially reproduced |
| ExsdHawkes mean - SD | 100 | 7.571 | 4.5 | not reproduced |
| ExsdHawkes mean | 100 | 8.18 | 6.9 | partially reproduced |
| ExsdHawkes mean + SD | 100 | 8.788 | 8.4 | reproduced |

Figure 1 (cell by cell in `exp2_figure1_comparison.csv`):

| curve | replicated (1e-9) | paper (1e-9) | reproduced | partially | not reproduced |
|---|---|---|---|---|---|
| Real data | 5.614 to 7.615 | 0.6 to 4.5 | 0 | 0 | 15 |
| ExsdHawkes | 7.391 to 8.365 | 2.2 to 4.5 | 0 | 0 | 15 |
| SD-Hawkes | 7.615 to 8.576 | 1 to 1.4 | 0 | 0 | 15 |
| Constant Hawkes | 8.227 to 8.542 | 1.8 to 1.9 | 0 | 0 | 12 |
| Poisson | 7.235 to 7.263 | 3 to 3 | 0 | 0 | 15 |

Figures 1 and 2 report different market values (4.5e-9 to 0.6e-9 against 8.1e-9 to 5.8e-9).
The replicated market curve is close to Figure 2.

| paper statement | holds | evidence | verdict |
|---|---|---|---|
| market curve inside the ExsdHawkes mean +/- SD band at every tau | no | 6 of 22 intervals | not reproduced |
| market curve flat (within 10%) for tau <= 0.01 s | yes | range/mean 0.060 | reproduced |
| market curve decays from tau = 0.01 s to tau = 100 s | yes | ratio 0.744 | reproduced |
| no divergent ExsdHawkes path | yes | 0 divergent | reproduced |
| SD-Hawkes diverges (explosive paths) | no | 0 divergent | not reproduced |
| Constant Hawkes underestimates the market curve at every tau | no | 0 of 22 intervals | not reproduced |
| Poisson underestimates the market curve at every tau | no | 9 of 22 intervals | not reproduced |
| ExsdHawkes is the closest model to the market curve | no | ExsdHawkes 0.161; SD-Hawkes 0.190; Constant Hawkes 0.177; Poisson 0.085 (mean absolute log ratio) | not reproduced |

No SD-Hawkes path is divergent, so its reported level of about 1.5e-7 is not reproduced
(`exp2_stability.csv`).

**Why the simulated curves are flat.** Applying the eq. (12) price impacts to the observed
event sequence gives back the market curve, so the impacts are not the cause. The observed
mid price tends to reverse after a move, while the simulated mid price does not: the fitted
kernels reproduce too little of this reversal.

## Residual-Based Goodness-of-Fit Diagnostics

Number of tabulated QQ quantiles (at theoretical quantiles 1 to 4) by verdict:

| tabulated quantiles | reproduced | partially | not reproduced |
|---|---|---|---|
| Figure 5, ExsdHawkes | 17 | 21 | 18 |
| Figure 5, Constant Hawkes | 6 | 19 | 31 |
| Figure 5, Poisson | 5 | 25 | 26 |
| Figure 6a, ExsdHawkes | 14 | 18 | 16 |

The unit-exponential hypothesis is not rejected at 5% (KS) for 3 of 14 ExsdHawkes event
types; it is rejected for the high-volume types. The i.i.d. Exp(1) statement is therefore
**not reproduced** as a whole. Empirical quantiles of the ACS and ACB
channels at s=1 (at theoretical quantiles 1 to 4): ACS 0.3852, 0.7448, 1.949, 6.855; ACB 0.6526, 1.13, 3.832, 3.869.

| paper statement | holds | evidence | verdict |
|---|---|---|---|
| ExsdHawkes has the smallest KS distance for AMS | yes | ExsdHawkes 0.180; SD-Hawkes 0.194; Constant Hawkes 0.186; Poisson 0.346 | reproduced |
| ExsdHawkes has the smallest KS distance for AMB | no | ExsdHawkes 0.255; SD-Hawkes 0.276; Constant Hawkes 0.254; Poisson 0.339 | not reproduced |
| Poisson has the largest mean KS distance across event types | yes | ExsdHawkes 0.179; SD-Hawkes 0.188; Constant Hawkes 0.193; Poisson 0.493 | reproduced |
| ExsdHawkes assigns no mass to unobserved transitions | yes | 0 | reproduced |
| SD-Hawkes assigns phantom mass to unobserved transitions | yes | 69.9732 | reproduced |
| aggressive channels at s=0 are identically zero at all lags | yes | max abs 0 | reproduced |
| cross-correlations of high-volume streams are flat past lag 0 (max abs <= 0.1) | yes | 30 pairs; largest single lag 0.048 | reproduced |
| all cross-correlations are flat past lag 0 (max abs <= 0.1) | no | 151 of 182 pairs above; independent streams of the same lengths give 149 | not reproduced |

The second statement fails because of short residual streams: independent unit-exponential
streams of the same lengths exceed the threshold about as often (Section 4.4 reports
cross-correlations near zero).

Self-correlation of the NMS and NMB residuals (Figure 7):

| residuals | lags 1-20 | paper | lags inside | verdict |
|---|---|---|---|---|
| NMS | 0.010 to 0.091 | 0.06 to 0.17 | 5 of 20 | partially reproduced |
| NMB | 0.025 to 0.149 | 0.06 to 0.17 | 11 of 20 | partially reproduced |

Figures: `exp3_qq_events.png`, `exp3_qq_channels_exsd.png`, `exp3_qq_channels_sd.png`,
`exp3_correlogram_events.png`, `exp3_correlogram_highlighted.png`,
`exp3_correlogram_channels.png`, `exp3_correlogram_aggressive_s0_gated.png`,
`exp3_correlogram_aggressive_s1_active.png`.

## Robustness and Generalization: ExsdHawkes on Mizuho

Sample: 64 sessions, 27917 events in the estimation window.

| quantity | replicated | paper (Table 1) | verdict |
|---|---|---|---|
| rho(1) | 0.7616 | 0.6212 | partially reproduced |
| rho(2+) | 1.157 | 0.8346 | not reproduced |
| rho_global | 0.907 | 0.6538 | partially reproduced |

Unlike the paper, rho(2+) is above one. Without the ALS and ALB offspring it is
0.8465. Sensitivity: `exp4_radius_sensitivity.csv`.

Figure 9:

| curve | tau (s) | replicated (1e-9) | paper (1e-9) | verdict |
|---|---|---|---|---|
| Real data | 0.0001 | 10.7 | 9.9 | reproduced |
| Real data | 0.005 | 11.27 | 9.3 | partially reproduced |
| Real data | 0.01 | 11.1 | 9.0 | partially reproduced |
| Real data | 0.03 | 10.53 | 8.2 | partially reproduced |
| Real data | 0.1 | 9.74 | 8.6 | partially reproduced |
| Real data | 0.2 | 9.245 | 8.1 | partially reproduced |
| Real data | 0.5 | 9.052 | 6.3 | partially reproduced |
| Real data | 1 | 8.905 | 7.6 | partially reproduced |
| Real data | 2 | 8.604 | 6.9 | partially reproduced |
| Real data | 5 | 8.609 | 6.3 | partially reproduced |
| Real data | 10 | 8.368 | 5.6 | partially reproduced |
| Real data | 30 | 8.067 | 5.1 | not reproduced |
| Real data | 100 | 7.711 | 5.2 | partially reproduced |
| ExsdHawkes mean | 0.0001 | 11.9 | 8.8 | partially reproduced |
| ExsdHawkes mean | 100 | 11.92 | 7.0 | not reproduced |

| paper statement | holds | evidence | verdict |
|---|---|---|---|
| rho(1) is sub-critical (< 1) | yes | 0.7616 | reproduced |
| rho(2+) is sub-critical (< 1) | no | 1.1574 | not reproduced |
| rho_global is sub-critical (< 1) | yes | 0.9070 | reproduced |
| no divergent ExsdHawkes path | yes | 0 divergent | reproduced |
| market curve inside the mean +/- SD band at every tau | no | 5 of 22 intervals | not reproduced |
| simulated mean decays from the smallest to the largest tau | no | ratio 1.002 | not reproduced |
| market curve decays from the smallest to the largest tau | yes | ratio 0.720 | reproduced |
| simulated mean has the order of magnitude of the market curve | yes | largest ratio 1.546 | reproduced |

## Deviations from the paper

- **Data.** The paper uses Nikkei NEEDS tick data with ten price levels of TSE 8306 and
  8411. This replication uses best quotes and trades of the US American depositary receipts
  `MUFG` and `MFG` from the Massive API (quotes and trades endpoints), a different market
  with fewer events. Whether this causes the differences in the numbers could not be tested,
  because the Tokyo data are proprietary.
- **Session.** New York time: pre-sampling 09:30 to 09:45, estimation 09:45 to 11:45
  (the paper: 15 minutes after the Tokyo open, then two hours).
- **Event reconstruction.** Only the best quotes are observed, so activity deeper in the
  book is not seen. Off-exchange prints are dropped. Quote changes are attributed to trades
  within 10 ms; removals are ordered before price improvements; a trade at the quote with no
  matching change is a non-aggressive market order. Event times are strictly increasing
  with a spacing of at least 100 microseconds.
- **Kernel state mark.** A parent is marked by the state in which it arrived, following the
  text of eq. (10) and the zero ALS and ALB rows of K(1) in Figure 3. Eq. (9) read literally
  marks the resulting state; that variant is in `exp1_marking_sensitivity.csv`.
- **Estimation.** The paper does not specify the optimizer or the treatment of sparse
  kernels: L-BFGS-B per excited type with several starts, alpha/beta at most 50, beta
  between 0.01 and 10000 per second; parents or excited types with no event have no kernel.
- **Stationary distribution.** Pi(x) is the share of time; the event-weighted choice is in
  `exp1_spectral_radii.csv`.
- **SD-Hawkes.** The paper does not specify how rows are forced to sum to one: a
  pseudo-count of 1 is added to every transition cell.
- **Price impact.** The paper gives no values for eq. (12): the mean observed mid change per
  event type and state is used.
- **Realized volatility.** Not defined in the paper: the sum of squared mid changes
  (previous tick, relative to the opening mid) per second, averaged over sessions.
- **Ensemble.** The paper does not specify its size: 50 paths per model. A session is
  stopped as divergent above 20 times the mean observed event count.
- **Residual correlograms.** Pearson correlation of residual sequences by event index, for
  pairs of streams with at least 10 index pairs. The paper gives no threshold for a flat
  panel: a largest absolute correlation over lags 1-20 of at most 0.1; high-volume streams
  have at least 1000 residuals.

## Not reproduced

- Cells of the Figure 3 branching matrices other than the six highlighted ones are not
  compared one by one.
- Figures 6b, 8, 10 and 11 are plotted and checked through the statements above, without a
  value-by-value comparison.
