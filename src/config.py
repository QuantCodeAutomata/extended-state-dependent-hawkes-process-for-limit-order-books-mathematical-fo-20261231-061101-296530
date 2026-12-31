"""All experiment parameters.

Sources refer to Kimura (arXiv:2604.23961) unless stated otherwise.
"""

# --- Data (all experiments) ---
# US ADR standing in for TSE 8306 Mitsubishi UFJ (Section 4 uses TSE data).
TICKER_8306 = "MUFG"
# US ADR standing in for TSE 8411 Mizuho (Section 4.5 uses TSE data).
TICKER_8411 = "MFG"
# First and last day of the sample (Section 4).
SAMPLE_START = "2020-10-01"
SAMPLE_END = "2020-12-31"
# NYSE holidays inside the sample; exchange calendar.
EXCHANGE_HOLIDAYS = ("2020-11-26", "2020-12-25")
# Start of the pre-sampling window, exchange local time: the market open (Section 4).
BURN_IN_START = "09:30"
# Start of the estimation window: 15 minutes after the open (Section 4).
ANALYSIS_START = "09:45"
# End of the estimation window: two hours of continuous trading (Section 4).
ANALYSIS_END = "11:45"
# Price tick of the ADRs in US dollars; exchange rule for stocks above $1.
TICK_SIZE = 0.01
# Exchange id of off-exchange (trade reporting facility) prints, which do not
# consume displayed liquidity; data-provider convention.
OFF_EXCHANGE_ID = 4
# Largest trade-to-quote time distance in seconds for attributing a quote change
# to a trade; not specified in the paper.
MATCH_WINDOW_S = 0.010
# Time resolution and minimum spacing of events in seconds (Section 4: 100 microseconds).
TIME_RESOLUTION_S = 1e-4

# --- Hawkes estimation (Sections 3.3, 3.4) ---
# Parent channels (type, state) with fewer events than this in the sample have
# zero kernel; not specified in the paper.
MIN_PARENT_EVENTS = 1
# Excited types with fewer events than this in the estimation window have a constant
# intensity (alpha = 0); not specified in the paper.
MIN_EXCITED_EVENTS = 1
# Alternative values of the two thresholds (applied jointly) for the sensitivity of
# the spectral radii; not specified in the paper.
MIN_EVENTS_SENSITIVITY = (30, 100, 300)
# Bounds of the branching ratio alpha/beta of one kernel; not specified in the paper.
BRANCHING_BOUNDS = (0.0, 50.0)
# Bounds of the kernel decay beta in 1/s (memory from 100 microseconds to 100 s);
# not specified in the paper.
DECAY_BOUNDS = (1e-2, 1e4)
# Starting branching ratio of every kernel; not specified in the paper.
INIT_BRANCHING = 0.02
# Starting decay in 1/s; not specified in the paper.
INIT_DECAY = 10.0
# Starting baseline as a share of the empirical event rate; not specified in the paper.
INIT_BASELINE_SHARE = 0.5
# Smallest admissible baseline intensity in events per second (nu > 0).
BASELINE_FLOOR = 1e-8
# Maximum L-BFGS-B iterations per excited event type; not specified in the paper.
MAX_ITERATIONS = 1000
# Relative log-likelihood tolerance of L-BFGS-B; not specified in the paper.
FIT_TOLERANCE = 1e-10
# Threads used to fit excited event types in parallel.
FIT_WORKERS = 4

# Pseudo-count added to every transition cell of the unconstrained SD-Hawkes, so that
# every row sums to one and every cell is positive; not specified in the paper.
SD_PSEUDO_COUNT = 1.0

# --- Simulation and signature plot (Sections 3.4.3, 3.6, 4.1) ---
# Sampling intervals tau in seconds (Figures 1, 2 and 9).
TAU_GRID = (
    1e-4, 2e-4, 2.5e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 3e-2, 1e-1,
    2e-1, 3e-1, 5e-1, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 30.0, 100.0,
)
# Simulated sessions per model; not specified in the paper.
N_PATHS = 200
# A simulated session is stopped as divergent after this multiple of the mean
# empirical number of events per session; not specified in the paper.
MAX_EVENTS_MULTIPLE = 20
# Base random seed of the simulations.
SEED = 20201001

# --- Residual diagnostics (Sections 3.7, 4.4) ---
# Largest lag of the residual cross-correlograms (Figures 7, 8, 10, 11).
MAX_LAG = 20
# Theoretical Exp(1) quantiles at which QQ plots are tabulated (Figures 5, 6).
QQ_TABLE_POINTS = (1.0, 2.0, 3.0, 4.0)
# Upper axis limit of the QQ plots in Exp(1) units (Figures 5, 6).
QQ_AXIS_LIMIT = 5.0
# Lags of the Ljung-Box whiteness test; not specified in the paper.
LJUNG_BOX_LAGS = 20
# Fewest index pairs for which a residual cross-correlation is computed;
# not specified in the paper.
MIN_CORRELATION_PAIRS = 10
