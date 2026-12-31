"""Transition gates, state-gated likelihood and spectral radii."""

import numpy as np
import pytest

from src import events, hawkes, reporting, residuals, signature, spectral, transition

N = events.N_TYPES


def brute_force_loglik(sample, excited, gate, nu, alpha, beta):
    """Direct O(N^2) evaluation of ln L_H for one excited type."""
    start, end = events.ANALYSIS_BOUNDS
    total = 0.0
    for day in range(sample.n_days):
        lo, hi = sample.offsets[day], sample.offsets[day + 1]
        time = sample.time[lo:hi]
        # Parents are marked by the state under which they arrived.
        marks = sample.prev_state[lo:hi]
        a = alpha[sample.etype[lo:hi], marks]
        b = beta[sample.etype[lo:hi], marks]
        for n in range(len(time)):
            if sample.etype[lo + n] == excited and start <= time[n] < end:
                past = time < time[n]
                total += np.log(nu + np.sum(a[past] * np.exp(-b[past] * (time[n] - time[past]))))
        edges = np.concatenate([[0.0], time, [end]])
        states = np.concatenate([[sample.prev_state[lo]], sample.state[lo:hi]])
        for i in range(len(edges) - 1):
            left, right = max(edges[i], start), min(edges[i + 1], end)
            if right <= left or not gate[states[i]]:
                continue
            past = time <= edges[i]
            decay = (np.exp(-b[past] * (left - time[past]))
                     - np.exp(-b[past] * (right - time[past])))
            total -= nu * (right - left) + np.sum(a[past] / b[past] * decay)
    return total


@pytest.mark.parametrize("gate", [[1, 1], [1, 0], [0, 1]])
def test_likelihood_and_gradient_match_brute_force(random_sample, gate):
    rng = np.random.default_rng(1)
    alpha = rng.uniform(0.0, 0.3, (N, 2))
    beta = rng.uniform(0.05, 2.0, (N, 2))
    nu, excited, step = 0.02, 3, 1e-6
    value, d_nu, d_alpha, d_beta = hawkes.log_likelihood(
        random_sample, excited, gate, nu, alpha, beta
    )

    def brute(nu_=nu, alpha_=alpha, beta_=beta):
        return brute_force_loglik(random_sample, excited, gate, nu_, alpha_, beta_)

    assert value == pytest.approx(brute(), rel=1e-9)
    assert d_nu == pytest.approx((brute(nu_=nu + step) - brute(nu_=nu - step)) / 2 / step, rel=1e-4)
    for index in [(3, 0), (5, 1)]:
        shift = np.zeros_like(alpha)
        shift[index] = step
        numeric = (brute(alpha_=alpha + shift) - brute(alpha_=alpha - shift)) / 2 / step
        assert d_alpha[index] == pytest.approx(numeric, rel=1e-4, abs=1e-6)
        numeric = (brute(beta_=beta + shift) - brute(beta_=beta - shift)) / 2 / step
        assert d_beta[index] == pytest.approx(numeric, rel=1e-4, abs=1e-6)


def test_kkt_transition_gates_unobserved_parents(random_sample):
    counts = transition.transition_counts(random_sample)
    counts[8, 0] = 0
    phi = transition.kkt_transition(counts)
    assert np.all(phi[8, 0] == 0)
    gate = transition.gates(phi)
    assert gate[8, 0] == 0 and set(np.unique(gate)) <= {0, 1}
    seen = counts.sum(axis=2) > 0
    assert np.allclose(phi.sum(axis=2)[seen], 1.0)


def test_unconstrained_transition_leaks_into_impossible_cells():
    counts = np.zeros((N, 2, 2), dtype=int)
    phi = transition.unconstrained_transition(counts, 1.0)
    assert np.allclose(phi.sum(axis=2), 1.0) and np.all(phi > 0)
    with pytest.raises(ValueError):
        transition.unconstrained_transition(counts, 0.0)


def test_occupancy_shares_sum_to_one(random_sample):
    for share in (transition.state_occupancy(random_sample),
                  transition.event_occupancy(random_sample)):
        assert share.shape == (2,)
        assert share.sum() == pytest.approx(1.0)


def test_price_impact_is_the_mean_mid_change():
    time = np.array([1000.0, 2000.0, 3000.0])
    day = events.DayEvents(
        "d", time, np.array([0, 0, 1]), np.array([0, 0, 0]), np.array([0, 0, 0]),
        np.array([0.01, 0.03, -0.01]), time, time,
    )
    by_state, pooled = transition.price_impact(events.stack_sessions([day]))
    assert by_state[0, 0] == pytest.approx(0.02)
    assert by_state[0, 1] == pytest.approx(pooled[0])
    assert by_state[1, 0] == pytest.approx(-0.01)


def test_realized_offspring_matches_brute_force(random_sample):
    rng = np.random.default_rng(2)
    alpha = rng.uniform(0.0, 0.3, (N, 2, N))
    beta = rng.uniform(0.05, 2.0, (N, 2, N))
    gate = np.ones((N, 2), dtype=np.int64)
    gate[3] = (1, 0)
    parent_type, state, excited = 5, 1, 3
    start, end = events.ANALYSIS_BOUNDS
    integral, parents = 0.0, 0
    for day in range(random_sample.n_days):
        lo, hi = random_sample.offsets[day], random_sample.offsets[day + 1]
        time = random_sample.time[lo:hi]
        edges = np.concatenate([[0.0], time, [end]])
        states = np.concatenate([[random_sample.prev_state[lo]], random_sample.state[lo:hi]])
        a, b = alpha[parent_type, state, excited], beta[parent_type, state, excited]
        for n in range(len(time)):
            if (random_sample.etype[lo + n], random_sample.prev_state[lo + n]) != (parent_type,
                                                                                  state):
                continue
            parents += start <= time[n] < end
            for i in range(len(edges) - 1):
                left = max(edges[i], start, time[n])
                right = min(edges[i + 1], end)
                if right > left and gate[excited, states[i]]:
                    integral += a / b * (np.exp(-b * (left - time[n]))
                                         - np.exp(-b * (right - time[n])))
    offspring = hawkes.realized_offspring(random_sample, alpha, beta, gate, by_arrival=True)
    assert offspring[state, parent_type, excited] == pytest.approx(integral / parents, rel=1e-8)


def test_fit_keeps_thin_channels_at_zero_and_gated_types_off(random_sample):
    gate = transition.gates(transition.kkt_transition(
        transition.transition_counts(random_sample)))
    gate[2] = (1, 0)
    fit = hawkes.fit_hawkes(random_sample, gate, min_parent_events=20,
                            min_excited_events=20, workers=1)
    counts = np.bincount(random_sample.etype * 2 + random_sample.prev_state, minlength=2 * N)
    thin = counts.reshape(N, 2) < 20
    assert np.all(fit.alpha[thin] == 0)
    assert np.all(fit.nu >= 0) and np.all(fit.alpha >= 0) and np.all(fit.beta > 0)


def test_poisson_rates_count_events_per_second(random_sample):
    start, end = events.ANALYSIS_BOUNDS
    rates = hawkes.poisson_rates(random_sample)
    total = rates.sum() * random_sample.n_days * (end - start)
    assert total == pytest.approx(random_sample.in_window().sum())


def test_branching_matrices_and_radii():
    alpha = np.zeros((2, 2, 2))
    alpha[:, 0] = [[1.0, 0.0], [0.0, 2.0]]
    alpha[:, 1] = [[3.0, 0.0], [0.0, 1.0]]
    beta = np.full((2, 2, 2), 4.0)
    matrices = spectral.branching_matrices(alpha, beta)
    assert matrices.shape == (2, 2, 2)
    assert spectral.spectral_radius(matrices[0]) == pytest.approx(0.5)
    assert spectral.spectral_radius(matrices[1]) == pytest.approx(0.75)
    mixed = spectral.global_spectral_radius(matrices, np.array([0.9, 0.1]))
    assert mixed == pytest.approx(0.475)
    with pytest.raises(ValueError):
        spectral.global_spectral_radius(matrices, np.array([0.5, 0.6]))
    with pytest.raises(ValueError):
        spectral.branching_matrices(alpha, np.zeros_like(beta))


def test_move_statistics_distinguishes_reversal_from_continuation():
    time = np.arange(1.0, 6.0)
    alternating = np.array([0.01, -0.01, 0.01, 0.0, -0.01])
    assert signature.move_statistics(time, alternating, 0.0, 10.0).tolist() == [-3, 3, 4]
    assert signature.move_statistics(time, np.abs(alternating), 0.0, 10.0).tolist() == [3, 3, 4]
    assert signature.move_statistics(time, alternating, 5.0, 10.0).tolist() == [0, 0, 1]


def test_radius_verdict_requires_the_reported_side_of_one():
    assert reporting.verdict(1.157, 0.8346) == "partially reproduced"
    assert reporting.radius_verdict(1.157, 0.8346) == "not reproduced"
    assert reporting.radius_verdict(0.82, 0.8632) == "reproduced"
    assert reporting.radius_verdict(0.907, 0.6538) == "partially reproduced"


def test_independent_streams_exceed_flat_band_only_when_short() -> None:
    assert residuals.independent_exceedances([5000, 5000], draws=5) == 0
    assert residuals.independent_exceedances([25, 25, 25], draws=5) > 3
