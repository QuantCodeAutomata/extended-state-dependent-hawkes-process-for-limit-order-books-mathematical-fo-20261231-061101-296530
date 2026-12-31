# Results

Replication of Akitoshi Kimura (2026), *Extended State-dependent Hawkes Process for Limit
Order Books: Mathematical Foundation and the Reproduction of Volatility Signature Plots*,
[arXiv:2604.23961v4](https://arxiv.org/abs/2604.23961) [stat.AP].

## KKT-Separable Maximum Likelihood Estimation of ExsdHawkes on MUFG and State-Dependent Spectral Radius Analysis

| quantity | replicated | paper (Table 1) | verdict |
|---|---|---|---|
| rho(1) | 0.821 | 0.8632 | reproduced |
| rho(2+) | 12.22 | 1.2978 | not reproduced |
| rho_global | 0.821 | 0.8993 | reproduced |

## Ensemble Monte Carlo Simulation and Volatility Signature Plot (MUFG)

The simulated and market curves are in `exp2_signature.csv`.

## Deviations from the paper

- The paper uses Nikkei NEEDS tick data of TSE 8306 and 8411. This replication uses quotes
  and trades of the US American depositary receipts `MUFG` and `MFG` from the Massive API.

## Not reproduced

- Residual diagnostics and the Mizuho experiment: the full runs are not yet reported here.
