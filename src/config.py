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
MIN_EVENTS_SENSITIVITY = (100,)
# A parent is marked by the book state under which it arrived (text of eq. 10 and the
# zero ALS/ALB rows of K(1) in Figure 3); False marks it by the state it leaves behind
# (literal reading of eq. 9).
KERNEL_BY_ARRIVAL_STATE = True
# Upper bound of the branching ratio alpha/beta of one kernel; not specified in the paper.
MAX_BRANCHING = 50.0
# Alternative upper bounds reported as a sensitivity check; not specified in the paper.
MAX_BRANCHING_SENSITIVITY = (5.0, 500.0)
# Bounds of the kernel decay beta in 1/s (memory from 100 microseconds to 100 s);
# not specified in the paper.
DECAY_BOUNDS = (1e-2, 1e4)
# Starting branching ratio of every kernel; not specified in the paper.
INIT_BRANCHING = 0.02
# Decay of kernels that are not estimated, in 1/s; not specified in the paper.
INIT_DECAY = 10.0
# Starting decays in 1/s of the restarts of the likelihood maximization; not specified
# in the paper.
INIT_DECAYS = (1.0, 10.0, 100.0)
# Fixed decay grid in 1/s of the concave sum-of-exponentials fit that supplies one more
# start; not specified in the paper.
START_DECAY_GRID = (0.1, 1.0, 10.0, 100.0, 1000.0, 1e4)
# L-BFGS-B iterations of that fit; not specified in the paper.
START_ITERATIONS = 200
# Starting baseline as a share of the empirical event rate; not specified in the paper.
INIT_BASELINE_SHARE = 0.5
# Smallest admissible baseline intensity in events per second (nu > 0).
BASELINE_FLOOR = 1e-8
# Maximum L-BFGS-B iterations per excited event type; not specified in the paper.
MAX_ITERATIONS = 5000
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
# Ensemble paths per model, each a replication of all sample sessions; not specified
# in the paper.
N_PATHS = 50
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

# Absolute residual cross-correlation at positive lags up to which a panel counts as
# flat (Section 4.4 reports values near zero); not specified in the paper.
FLAT_CORRELATION = 0.1
# Streams with at least this many residuals form the high-volume panels;
# not specified in the paper.
HIGH_VOLUME_RESIDUALS = 1000
# Draws of independent Exp(1) streams that give the small-sample reference of the
# cross-correlations; not specified in the paper.
INDEPENDENT_DRAWS = 100

# --- Values reported in the paper, used only for comparison ---
# rho(1), rho(2+), rho_global of TSE 8306 (Table 1).
PAPER_RADII_8306 = (0.8632, 1.2978, 0.8993)
# rho(1), rho(2+), rho_global of TSE 8411 (Table 1).
PAPER_RADII_8411 = (0.6212, 0.8346, 0.6538)
# Percent probability of moving to x=1 from x=1, in event-type order (Figure 4).
PAPER_PHI_X1_TO_1 = (100, 100, 100, 100, 100, 100, 0, 0, 0, 0, 0, 0, 99, 99)
# Percent probability of moving to x=1 from x=2+, in event-type order (Figure 4).
PAPER_PHI_X2_TO_1 = (0, 0, 0, 0, 0, 0, 0, 0, 97, 97, 0, 0, 98, 98)
# Highlighted branching ratios: (state index, parent, excited, value) (Figure 3).
PAPER_BRANCHING = (
    (0, "AMS", "NLS", 4.60), (0, "AMB", "NLB", 4.88), (1, "AMS", "NCB", 3.65),
    (1, "MLS", "NCB", 4.88), (1, "ACB", "NLB", 2.95), (1, "NMB", "NLB", 2.42),
)
# Sampling intervals of the model comparison table (Figure 1), seconds.
PAPER_FIG1_TAUS = (
    1e-4, 1e-3, 1e-2, 2e-2, 3e-2, 1e-1, 2e-1, 3e-1, 1.0, 2.0, 3.0, 10.0, 20.0, 30.0, 100.0,
)
# Realized volatility in units of 1e-9 at PAPER_FIG1_TAUS; 0 marks a blank cell (Figure 1).
PAPER_FIG1_REAL = (4.5, 4.5, 4.5, 4.5, 4.5, 4.0, 3.5, 3.0, 2.5, 1.8, 1.5, 1.2, 0.7, 0.6, 0.6)
PAPER_FIG1_EXSD = (4.5, 4.5, 4.5, 4.5, 4.5, 4.5, 4.5, 4.5, 4.5, 4.0, 3.8, 3.0, 2.5, 2.3, 2.2)
PAPER_FIG1_SD = (1.3, 1.3, 1.3, 1.3, 1.3, 1.4, 1.4, 1.4, 1.4, 1.3, 1.2, 1.1, 1.0, 1.0, 1.2)
PAPER_FIG1_CONSTANT = (0, 0, 0, 1.9, 1.9, 1.8, 1.8, 1.8, 1.8, 1.8, 1.8, 1.8, 1.8, 1.8, 1.8)
PAPER_FIG1_POISSON = (3.0,) * 15
# (tau in seconds, realized volatility in 1e-9) of TSE 8306 market data (Figure 2).
PAPER_FIG2_REAL = ((1e-4, 8.1), (1e-3, 8.1), (1e-2, 8.0), (1e-1, 7.5), (1.0, 6.3), (5.0, 5.8))
# (tau, mean - SD, mean, mean + SD) of the ExsdHawkes ensemble in 1e-9 (Figure 2).
PAPER_FIG2_BAND = ((1e-4, 7.2, 8.0, 8.8), (100.0, 4.5, 6.9, 8.4))
# (tau, realized volatility in 1e-9) of TSE 8411 market data (Figure 9).
PAPER_FIG9_REAL = (
    (1e-4, 9.9), (5e-3, 9.3), (1e-2, 9.0), (3e-2, 8.2), (1e-1, 8.6), (2e-1, 8.1), (5e-1, 6.3),
    (1.0, 7.6), (2.0, 6.9), (5.0, 6.3), (10.0, 5.6), (30.0, 5.1), (100.0, 5.2),
)
# (tau, ExsdHawkes ensemble mean in 1e-9) for TSE 8411 (Figure 9).
PAPER_FIG9_MEAN = ((1e-4, 8.8), (100.0, 7.0))
# Empirical residual quantiles at QQ_TABLE_POINTS per event type (Figure 5),
# rows in event-type order.
PAPER_QQ_EXSD = (
    (0.8, 2.0, 3.4, 4.6), (0.3, 0.8, 1.4, 2.2), (0.8, 2.0, 3.4, 4.6), (0.3, 0.8, 1.4, 2.2),
    (0.8, 1.8, 3.0, 4.2), (0.3, 0.8, 1.4, 2.2), (0.8, 1.8, 3.0, 4.2), (0.3, 0.8, 1.4, 2.2),
    (0.8, 1.8, 2.8, 3.8), (0.8, 1.8, 2.8, 3.8), (0.8, 1.8, 3.0, 4.2), (0.8, 1.8, 2.8, 3.8),
    (0.8, 1.8, 2.8, 3.8), (0.8, 1.8, 2.8, 4.0),
)
PAPER_QQ_CONSTANT = (
    (0.4, 1.2, 2.0, 2.7), (0.2, 0.6, 1.2, 2.0), (0.4, 1.8, 2.4, 3.4), (0.2, 0.6, 1.2, 2.0),
    (0.4, 1.4, 2.4, 3.2), (0.2, 0.6, 1.2, 2.0), (0.4, 1.4, 2.4, 3.2), (0.2, 0.6, 1.2, 2.0),
    (0.4, 1.2, 1.8, 2.4), (0.4, 1.2, 1.8, 2.4), (0.4, 1.4, 2.4, 3.2), (0.4, 1.2, 2.4, 3.2),
    (0.4, 1.4, 2.4, 3.2), (0.4, 1.4, 2.4, 3.6),
)
PAPER_QQ_POISSON = (
    (0.8, 2.0, 3.4, 5.0), (0.4, 1.4, 2.4, 3.6), (0.8, 2.0, 3.4, 4.6), (0.4, 1.4, 2.4, 3.6),
    (0.8, 1.8, 3.0, 4.2), (0.4, 1.4, 2.4, 3.6), (0.8, 1.8, 3.0, 4.2), (0.4, 1.4, 2.4, 3.6),
    (0.8, 1.8, 2.8, 3.8), (0.8, 1.8, 2.8, 3.8), (0.8, 1.8, 3.0, 4.2), (0.8, 1.8, 2.8, 3.8),
    (0.8, 1.8, 3.0, 4.0), (0.8, 1.8, 2.8, 4.0),
)
# ExsdHawkes total-residual quantiles at QQ_TABLE_POINTS:
# (type, state index, quantiles) (Figure 6a). Aggressive types are tabulated as zero.
PAPER_QQ_CHANNELS = (
    ("NMS", 0, (1.0, 2.0, 3.0, 4.0)), ("NMS", 1, (1.0, 3.0, 5.0, 9.0)),
    ("NMB", 0, (0.8, 1.6, 2.4, 3.2)), ("NMB", 1, (0.8, 1.6, 2.4, 3.2)),
    ("NLS", 0, (1.0, 2.0, 3.0, 4.0)), ("NLS", 1, (1.0, 2.0, 3.0, 5.0)),
    ("NLB", 0, (1.0, 2.0, 3.0, 4.0)), ("NLB", 1, (1.0, 2.0, 3.0, 4.0)),
    ("AMS", 0, (0.0, 0.0, 0.0, 0.0)), ("AMS", 1, (0.0, 0.0, 0.0, 0.0)),
    ("ACS", 1, (0.0, 0.0, 0.0, 0.0)), ("MLS", 1, (0.0, 0.0, 0.0, 0.0)),
)
# Self-correlation range of the NMS/NMB residuals at positive lags (Figure 7, Section 4.4.1).
PAPER_SELF_CORRELATION_RANGE = (0.06, 0.17)
