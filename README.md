# Extended State-dependent Hawkes Process for Limit Order Books

Replication of Akitoshi Kimura (2026), *Extended State-dependent Hawkes Process for Limit
Order Books: Mathematical Foundation and the Reproduction of Volatility Signature Plots*,
[arXiv:2604.23961v4](https://arxiv.org/abs/2604.23961) [stat.AP].

The paper introduces the ExsdHawkes process: a 14-type state-dependent Hawkes model of the
limit order book in which transition probabilities that are physically impossible are zero,
so that the intensity of an event type is gated by the current spread state.

## What is reproduced

| Experiment | Content | Paper |
|---|---|---|
| `exp.exp1` | Separable maximum likelihood estimation and state-dependent spectral radii, Mitsubishi UFJ | Table 1, Figures 3 and 4 |
| `exp.exp2` | Volatility signature plot of the market and of four simulated models, Mitsubishi UFJ | Figures 1 and 2 |
| `exp.exp3` | Residual QQ plots and cross-correlograms of the four models, Mitsubishi UFJ | Figures 5 to 8, 10 and 11 |
| `exp.exp4` | Estimation and signature plot for Mizuho | Table 1, Figure 9 |

The paper uses Nikkei NEEDS tick data of the Tokyo Stock Exchange (codes 8306 and 8411),
which is proprietary. This repository uses top-of-book quotes and trades of the US
American depositary receipts of the same companies (`MUFG` and `MFG`), October to December
2020, from the Massive API. Results, verdicts and all deviations are in
[`results/RESULTS.md`](results/RESULTS.md).

## Layout

```
src/        config.py (all parameters), event reconstruction, likelihood, simulation,
            residuals, signature plot, spectral radii
data/       data_loader.py: quotes and trades from the Massive REST API
exp/        one script per experiment
tests/      pytest tests
results/    summary tables, figures and RESULTS.md
```

## Setup

Python 3.12.

```bash
pip install -r requirements.txt
cp .env.example .env   # then fill in MASSIVE_API_KEY
```

Only `MASSIVE_API_KEY` (https://massive.com/) is needed: the experiments use quotes and
trades and load no OHLCV bars. Downloads are cached in `/tmp/lob_cache`; set
`LOB_CACHE_DIR` to change the directory.

## Run

From the repository root:

```bash
python -m pytest                        # all tests
python -m pytest -m "not market_data"   # tests without the API
python -m exp.exp1
python -m exp.exp2                      # --paths N changes the simulated sessions per model
python -m exp.exp3
python -m exp.exp4                      # --paths N changes the simulated sessions
```

`./reproduce.sh` runs the tests and the four experiments in this order.

## Runtime

The full paper configuration (the whole quarter and both stocks) is the default of every
script. The first download of the quotes and trades takes about 7 minutes.
