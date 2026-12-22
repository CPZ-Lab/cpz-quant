"""Hierarchical and risk-budgeting allocators against published references.

Reference weights come from ``tests/fixtures/allocator_reference.npz``
(PyPortfolioOpt and riskfolio-lib outputs on frozen returns; see
``tests/reference/generate_allocator_fixture.py``).
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pytest
from cpz_quant.portfolio.optimization import (
    _build_matrices,
    _cluster_labels,
    _optimal_bisect,
    _quasi_block_diag_objective,
    build_permutation_qubo,
    hierarchical_equal_risk_contribution,
    hierarchical_risk_parity,
    nested_clustered_optimization,
    quantum_inspired_hrp,
    risk_parity,
    schur_complementary_allocation,
)

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "allocator_reference.npz"


@pytest.fixture(scope="module")
def ref():
    with np.load(FIXTURE, allow_pickle=False) as npz:
        return {k: npz[k] for k in npz.files}


@pytest.fixture(scope="module")
def rets(ref):
    names = [str(n) for n in ref["names"]]
    return {k: ref["returns"][:, i].tolist() for i, k in enumerate(names)}


def _vector(weights, names):
    return np.array([weights[k] for k in names])


# ── HRP: Lopez de Prado (2016), #3016 ────────────────────────────────


@pytest.mark.parametrize("method", ["single", "ward"])
def test_hrp_matches_pyportfolioopt(ref, rets, method):
    # The paper splits each cluster by inverse VARIANCE: alpha = 1 - V1/(V1+V2).
    # The old inverse-volatility split was 8 to 10 points off on this data.
    w = hierarchical_risk_parity(rets, linkage_method=method).weights
    np.testing.assert_allclose(_vector(w, list(rets)), ref[f"hrp_{method}"], atol=1e-6)


def test_hrp_two_assets_is_inverse_variance():
    # Hand computation: with two assets the single split gives
    # w_1 = 1 - var_1 / (var_1 + var_2) = var_2 / (var_1 + var_2).
    rng = np.random.default_rng(4)
    a, b = rng.normal(0, 0.01, 500), rng.normal(0, 0.02, 500)
    w = hierarchical_risk_parity({"a": a.tolist(), "b": b.tolist()}).weights
    va, vb = np.var(a, ddof=1), np.var(b, ddof=1)
    assert w["a"] == pytest.approx(vb / (va + vb), abs=1e-6)


def test_hrp_single_asset_is_fully_invested():
    # Used to crash inside scipy's linkage on an empty distance matrix.
    r = hierarchical_risk_parity({"SPY": [0.01, -0.02, 0.005, 0.003] * 30})
    assert r.weights == {"SPY": 1.0}


def test_schur_gamma_zero_still_equals_fixed_hrp(ref, rets):
    w = schur_complementary_allocation(rets, gamma=0.0, linkage_method="single").weights
    np.testing.assert_allclose(_vector(w, list(rets)), ref["hrp_single"], atol=1e-6)


# ── HERC: Raffinot (2018), #3016 ─────────────────────────────────────


@pytest.mark.parametrize("k", [2, 3, 4, 5])
def test_herc_follows_the_dendrogram_like_riskfolio(ref, rets, k):
    # Splitting the ordered cluster list in halves instead of following the
    # tree left these weights up to 36 points off at k = 5.
    r = hierarchical_equal_risk_contribution(rets, linkage_method="ward", n_clusters=k)
    np.testing.assert_allclose(_vector(r.weights, list(rets)), ref[f"herc_ward_k{k}"], atol=1e-6)
    assert r.info["n_clusters"] == k


def test_herc_rejects_impossible_cluster_count(rets):
    with pytest.raises(ValueError, match="n_clusters"):
        hierarchical_equal_risk_contribution(rets, n_clusters=99)


# ── Quantum-inspired HRP seriation, #3017 ────────────────────────────


def _three_groups(seed=5, n_days=600):
    """9 assets in 3 groups, listed so that the groups interleave."""
    rng = np.random.default_rng(seed)
    f = rng.normal(0, 0.01, (n_days, 3))
    return {
        f"g{k % 3}_{k}": (f[:, k % 3] + rng.normal(0, 0.004 * (1 + k % 4), n_days)).tolist()
        for k in range(9)
    }


def _similarity(rets):
    _, _, cov = _build_matrices(rets)
    sd = np.sqrt(np.diag(cov))
    return np.abs(cov / np.outer(sd, sd))


def _objective_of_order(sim, order):
    positions = np.empty(len(order), dtype=int)
    positions[np.asarray(order)] = np.arange(len(order))
    return _quasi_block_diag_objective(sim, positions)


def _exact_minimum(sim):
    """min over all position vectors of sum_ij A_ij (p_i - p_j)^2, by enumeration."""
    n = sim.shape[0]
    perms = np.array(list(itertools.permutations(range(n))), dtype=float)
    best = np.inf
    for chunk in np.array_split(perms, max(1, len(perms) // 20_000)):
        diff = chunk[:, :, None] - chunk[:, None, :]
        best = min(best, float(np.min(np.einsum("ij,kij->k", sim, diff * diff))))
    return best


def test_qhrp_brute_force_uses_the_optimal_order_forwards():
    rets = _three_groups()
    sim = _similarity(rets)
    r = quantum_inspired_hrp(rets, backend="brute_force")
    order = r.info["permutation"]
    best = _exact_minimum(sim)
    # Reading the solved positions as an order (backwards) scored 222.9 vs 52.0.
    assert _objective_of_order(sim, order) == pytest.approx(best, rel=1e-12)
    assert r.info["objective_value"] == pytest.approx(best, rel=1e-12)
    groups = [int(str(list(rets)[i])[1]) for i in order]
    assert groups[0:3] == [groups[0]] * 3 and groups[3:6] == [groups[3]] * 3


def test_qhrp_heuristic_reorders_a_dense_matrix():
    rets = _three_groups()
    sim = _similarity(rets)
    order = quantum_inspired_hrp(rets, backend="heuristic").info["permutation"]
    # Reverse Cuthill-McKee returned the columns reversed (W = 199.3 against
    # an exact minimum of 52.0). The heuristic lands within 0.01% of it here
    # and keeps each group together.
    assert _objective_of_order(sim, order) == pytest.approx(_exact_minimum(sim), rel=1e-4)
    groups = [int(str(list(rets)[i])[1]) for i in order]
    assert groups[0:3] == [groups[0]] * 3 and groups[3:6] == [groups[3]] * 3


@pytest.mark.parametrize("backend", ["heuristic", "brute_force"])
def test_qhrp_weights_do_not_depend_on_column_order(backend):
    rets = _three_groups()
    base = quantum_inspired_hrp(rets, backend=backend).weights
    rng = np.random.default_rng(0)
    for _ in range(4 if backend == "heuristic" else 2):
        shuffled = {k: rets[k] for k in rng.permutation(list(rets))}
        w = quantum_inspired_hrp(shuffled, backend=backend).weights
        assert max(abs(w[k] - base[k]) for k in rets) < 1e-9


def test_qhrp_qubo_solution_is_decoded_as_positions():
    rets = {k: v for k, v in list(_three_groups().items())[:4]}
    sim = _similarity(rets)
    n = len(rets)
    best = min(itertools.permutations(range(n)),
               key=lambda p: _quasi_block_diag_objective(sim, np.array(p)))

    class OneHot:
        """Stands in for an annealer that found the optimum positions."""

        def solve(self, Q):
            assert Q.shape == build_permutation_qubo(sim).shape
            x = np.zeros(n * n)
            for asset, position in enumerate(best):
                x[asset * n + position] = 1.0
            return x

    r = quantum_inspired_hrp(rets, solver=OneHot())
    assert r.info["permutation"] == [int(i) for i in np.argsort(best)]
    assert r.info["qubo_feasible"] is True


@pytest.mark.parametrize("n", [5, 28, 41])
def test_qhrp_split_takes_the_first_of_tied_splits(n):
    # Equal similarities: every split has the same average coupling in exact
    # arithmetic, so the rule "first minimum" must pick k = 1 however the sums
    # round (summation order once made n = 28 pick 21 or 8).
    sim = np.full((n + 3, n + 3), 0.37)
    np.fill_diagonal(sim, 1.0)
    indices = list(range(3, n + 3))[::-1]
    left, right = _optimal_bisect(sim, indices)
    assert left == indices[:1] and right == indices[1:]


def test_qhrp_split_prefers_the_strictly_better_split():
    # Two blocks of 3 and 5: cutting between them is strictly best.
    sim = np.full((8, 8), 0.1)
    sim[:3, :3] = sim[3:, 3:] = 0.9
    np.fill_diagonal(sim, 1.0)
    left, right = _optimal_bisect(sim, list(range(8)))
    assert left == [0, 1, 2] and right == [3, 4, 5, 6, 7]


def test_qhrp_split_is_inverse_variance():
    # Two assets: the only split gives the HRP inverse-variance weights.
    rng = np.random.default_rng(9)
    a, b = rng.normal(0, 0.01, 400), rng.normal(0, 0.03, 400)
    w = quantum_inspired_hrp({"a": a.tolist(), "b": b.tolist()}, backend="brute_force").weights
    va, vb = np.var(a, ddof=1), np.var(b, ddof=1)
    assert w["a"] == pytest.approx(vb / (va + vb), abs=1e-6)


# ── Risk parity, #3124 ───────────────────────────────────────────────


def _stock_bond(rho=-0.6, seed=2020):
    rng = np.random.default_rng(seed)
    z = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], 252)
    return {"SPY": (0.021 * z[:, 0]).tolist(), "TLT": (0.0135 * z[:, 1]).tolist()}


@pytest.mark.parametrize("rho", [-0.6, -0.9, 0.3])
def test_risk_parity_two_assets_closed_form(rho):
    # Closed form: equal risk contributions for two assets need
    # w_1 sigma_1 = w_2 sigma_2 whatever the correlation, so
    # w_SPY = sigma_TLT / (sigma_SPY + sigma_TLT). The old multiplicative
    # update took a square root of a negative contribution and gave NaN.
    pair = _stock_bond(rho)
    r = risk_parity(pair)
    s_spy, s_tlt = (np.std(pair[k], ddof=1) for k in ("SPY", "TLT"))
    assert r.weights["SPY"] == pytest.approx(s_tlt / (s_spy + s_tlt), abs=1e-9)
    assert r.weights["TLT"] == pytest.approx(s_spy / (s_spy + s_tlt), abs=1e-9)
    assert np.isfinite(r.sharpe_ratio) and r.volatility > 0


def test_risk_parity_matches_riskfolio(ref):
    names = ["EQ1", "EQ2", "BD1", "BD2", "GLD"]
    all_names = [str(n) for n in ref["names"]]
    rets = {k: ref["returns"][:, all_names.index(k)].tolist() for k in names}
    r = risk_parity(rets)
    np.testing.assert_allclose(_vector(r.weights, names), ref["risk_parity"], atol=1e-5)
    contributions = np.array(list(r.info["risk_contributions"].values()))
    np.testing.assert_allclose(contributions, 0.2, atol=1e-9)


def test_risk_parity_budget_must_cover_every_asset():
    with pytest.raises(ValueError, match="budget"):
        risk_parity(_stock_bond(), budget={"SPY": 0.5})


def test_risk_parity_budget_is_honoured():
    r = risk_parity(_stock_bond(), budget={"SPY": 0.25, "TLT": 0.75})
    assert r.info["risk_contributions"]["SPY"] == pytest.approx(0.25, abs=1e-9)


# ── NCO max-Sharpe in a falling market, #3131 ────────────────────────


def _falling_market(seed=22, n_days=252):
    rng = np.random.default_rng(seed)
    eq, rates = rng.normal(0, 0.012, n_days), rng.normal(0, 0.006, n_days)
    cols = {
        "SPY": eq - 1.2e-3, "QQQ": 1.3 * eq + rng.normal(0, 0.005, n_days) - 1.6e-3,
        "EFA": 0.9 * eq + rng.normal(0, 0.005, n_days) - 8e-4,
        "IEF": -0.1 * eq + 0.6 * rates + rng.normal(0, 0.002, n_days) - 6e-4,
        "TLT": -0.3 * eq + 1.5 * rates + rng.normal(0, 0.004, n_days) - 1.1e-3,
    }
    return {k: v.tolist() for k, v in cols.items()}


def test_nco_max_sharpe_refuses_when_no_tangency_portfolio_exists():
    rets = _falling_market()
    _, mu, cov = _build_matrices(rets)
    # 1' Sigma^-1 mu < 0: normalising Sigma^-1 mu flips it into the
    # lowest-Sharpe mix, which is what NCO used to return.
    assert np.ones(len(mu)) @ np.linalg.solve(cov, mu) < 0
    with pytest.raises(ValueError, match="nested_clustered_optimization.*no fully invested") as err:
        nested_clustered_optimization(rets, objective="max_sharpe", n_clusters=1)
    assert "'SPY'" in str(err.value) and "long-only" not in str(err.value)
    with pytest.raises(ValueError, match="nested_clustered_optimization.*no fully invested"):
        nested_clustered_optimization(rets, objective="max_sharpe")


def _eight_etfs(seed, n_days=252):
    rng = np.random.default_rng(seed)
    eq, rates, gold, cm = (rng.normal(0, s, n_days) for s in (0.011, 0.006, 0.009, 0.012))
    cols = {
        "SPY": eq + rng.normal(0, 0.002, n_days) + 4e-4,
        "QQQ": 1.25 * eq + rng.normal(0, 0.005, n_days) + 5e-4,
        "EFA": 0.85 * eq + rng.normal(0, 0.005, n_days) + 2e-4,
        "EEM": 0.95 * eq + rng.normal(0, 0.009, n_days) + 1e-4,
        "IEF": -0.12 * eq + 0.55 * rates + rng.normal(0, 0.0015, n_days) + 1e-4,
        "TLT": -0.3 * eq + 1.4 * rates + rng.normal(0, 0.004, n_days) + 1.5e-4,
        "GLD": 0.05 * eq + 0.2 * rates + gold + 2e-4,
        "DBC": 0.35 * eq + cm + 1e-4,
    }
    return {k: v.tolist() for k, v in cols.items()}


def test_nco_max_sharpe_absorbs_a_cluster_with_a_negative_sum():
    # One cluster has 1'Sigma_c^-1 mu_c < 0; the cluster-level step weights it
    # negatively, so NCO still has a fully invested maximum-Sharpe answer.
    rets = _eight_etfs(0)
    ids, mu, cov = _build_matrices(rets)
    labels, uniq = _cluster_labels(cov, "ward", None)
    clusters = [list(np.flatnonzero(labels == c)) for c in uniq]
    directions = [np.linalg.solve(cov[np.ix_(idx, idx)], mu[idx]) for idx in clusters]
    assert min(d.sum() for d in directions) < 0
    # Reference: the best Sharpe of any mix of the cluster directions u_a is
    # sqrt(m' C^-1 m) with m_a = u_a' mu and C_ab = u_a' Sigma u_b.
    U = np.zeros((len(ids), len(clusters)))
    for a, (idx, d) in enumerate(zip(clusters, directions)):
        U[idx, a] = d
    m, C = U.T @ mu, U.T @ cov @ U
    best = float(np.sqrt(m @ np.linalg.solve(C, m)))
    r = nested_clustered_optimization(rets, objective="max_sharpe")
    w = _vector(r.weights, ids)
    assert w.sum() == pytest.approx(1.0, abs=1e-9)
    assert (w @ mu) / np.sqrt(w @ cov @ w) == pytest.approx(best, rel=1e-6)


def test_nco_max_sharpe_one_cluster_is_the_tangency_portfolio():
    rng = np.random.default_rng(3)
    rets = {k: (rng.normal(0, 0.01, 500) + d).tolist()
            for k, d in zip("ABCD", (4e-4, 6e-4, 3e-4, 5e-4))}
    _, mu, cov = _build_matrices(rets)
    expected = np.linalg.solve(cov, mu)
    expected /= expected.sum()
    r = nested_clustered_optimization(rets, objective="max_sharpe", n_clusters=1)
    np.testing.assert_allclose(_vector(r.weights, list(rets)), expected, atol=1e-6)


def _hedged_pair(rho, n_days=252):
    """Two series whose sample correlation is exactly *rho*."""
    z = np.random.default_rng(3328).normal(size=(n_days, 2))
    q, _ = np.linalg.qr(z - z.mean(axis=0))
    return {"FUND": (0.2 * q[:, 0]).tolist(),
            "INVERSE": (0.201 * (rho * q[:, 0] + np.sqrt(1 - rho ** 2) * q[:, 1])).tolist()}


@pytest.mark.parametrize("rho", [-0.995, -0.9999, -0.999999])
def test_risk_parity_solves_a_fund_with_its_inverse_fund_by_default(rho):
    r = risk_parity(_hedged_pair(rho))
    # Closed form at any correlation: w_1 = sigma_2 / (sigma_1 + sigma_2).
    assert r.weights["FUND"] == pytest.approx(0.201 / 0.401, abs=1e-8)
    assert r.info["risk_contributions"]["FUND"] == pytest.approx(0.5, abs=1e-6)


def test_risk_parity_hedge_pair_inside_a_basket():
    basket = _hedged_pair(-0.995)
    basket["GOLD"] = np.random.default_rng(1).normal(0, 0.01, 252).tolist()
    r = risk_parity(basket)
    w = np.array([r.weights[k] for k in basket])
    marginal = np.cov(np.array(list(basket.values()))) @ w
    np.testing.assert_allclose(w * marginal / (w @ marginal), 1 / 3, atol=1e-8)


def test_risk_parity_exact_inverse_has_no_risk_to_share():
    fund = _hedged_pair(-0.995)["FUND"]
    with pytest.raises(RuntimeError, match="exact inverse"):
        risk_parity({"FUND": fund, "INVERSE": [-2 * v for v in fund]})


def test_risk_parity_loose_tolerance_still_returns_weights():
    """A loose tolerance is a valid request, not a riskless mix."""
    rng = np.random.default_rng(4)
    vols = np.array([0.005, 0.02, 0.06, 0.09])
    data = (rng.standard_normal((400, 4)) + rng.standard_normal((400, 1))) * vols
    rets = {a: data[:, i].tolist() for i, a in enumerate("ABCD")}
    cov = np.cov(data, rowvar=False)
    budget = {"A": 0.05, "B": 0.15, "C": 0.1, "D": 0.7}
    for tolerance in (0.5, 0.2, 0.1, 0.03, 1e-2):
        result = risk_parity(rets, budget=budget, tolerance=tolerance)
        w = np.array([result.weights[a] for a in rets])
        share = w * (cov @ w) / (w @ cov @ w)
        np.testing.assert_allclose(share, [budget[a] for a in rets], atol=1e-5)
