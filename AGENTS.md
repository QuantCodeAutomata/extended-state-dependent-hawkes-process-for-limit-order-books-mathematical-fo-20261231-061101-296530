# AGENTS.md

Replication of Akitoshi Kimura (2026), *Extended State-dependent Hawkes Process for Limit
Order Books: Mathematical Foundation and the Reproduction of Volatility Signature Plots*
(arXiv:2604.23961v4): separable estimation of the gated state-dependent Hawkes model,
spectral radii, ensemble volatility signature plots and residual diagnostics.

## Layout

| Path | Content |
|---|---|
| `src/config.py` | every experiment parameter and the values reported in the paper |
| `src/events.py` | 14-type event reconstruction from best bid/offer quotes and trades |
| `src/transition.py` | transition probabilities, gates, price impact |
| `src/hawkes.py` | gated exponential-kernel likelihood and its maximization |
| `src/models.py` | ExsdHawkes, SD-Hawkes, Constant Hawkes and Poisson fits |
| `src/simulate.py`, `src/signature.py` | thinning simulation and realized volatility |
| `src/residuals.py`, `src/spectral.py` | time-change residuals, branching matrices |
| `src/reporting.py` | tables, figures and verdicts |
| `data/data_loader.py` | quotes and trades from the Massive REST API |
| `exp/exp1.py` to `exp/exp4.py` | the four experiments |
| `tests/` | pytest tests |
| `results/` | aggregate tables, figures and `RESULTS.md` |

## Commands

```bash
pip install -r requirements.txt
python -m pytest                        # all tests
python -m pytest -m "not market_data"   # tests without the API
python -m exp.exp1                      # Table 1, Figures 3 and 4
python -m exp.exp2                      # Figures 1 and 2 (--paths N)
python -m exp.exp3                      # Figures 5-8, 10, 11
python -m exp.exp4                      # Table 1 (8411), Figure 9 (--paths N)
./reproduce.sh                          # tests and all experiments
```

The defaults of every script are the full configuration: the whole quarter and both
stocks.

## Conventions

- Parameters live only in `src/config.py` as module-level variables.
- Market data is loaded only by `data/data_loader.py`; downloads are cached outside the
  repository (`/tmp/lob_cache`, or `LOB_CACHE_DIR`).
- Tests of components use synthetic inputs; tests marked `market_data` use a short slice
  of the real data and are skipped without the API key.
- API keys are read from the environment or an uncommitted `.env` (see `.env.example`).
- Only aggregate tables and static figures are committed to `results/`.
- A rerun of the experiments overwrites the files in `results/`. The numbers and verdicts
  in `results/RESULTS.md` are written by hand and must be checked against the new files.
