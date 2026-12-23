"""The QUBO picker returns the number of assets asked for, and the best such set."""

from itertools import combinations

import numpy as np
import pytest
from cpz_quant.portfolio.optimization import qubo_portfolio_selection


def _coins():
    rng = np.random.default_rng(3411)
    market = rng.normal(0.001, 0.035, 750)
    return {f"COIN{i}": (b * market + rng.normal(0.0003 * i, 0.02 + 0.003 * i, 750)).tolist()
            for i, b in enumerate(np.linspace(0.6, 1.5, 10))}


@pytest.mark.parametrize("risk_aversion", [0.5, 10, 50, 100, 500])
def test_picks_the_best_set_of_the_requested_size(risk_aversion):
    coins = _coins()
    data = np.array(list(coins.values()))
    mu, cov = data.mean(axis=1) * 252, np.cov(data) * 252

    def cost(c):
        return risk_aversion * cov[np.ix_(c, c)].sum() - mu[list(c)].sum()

    best = min(combinations(range(10), 4), key=cost)
    result = qubo_portfolio_selection(coins, target_k=4, risk_aversion=risk_aversion)
    assert result.selected_assets == [f"COIN{i}" for i in best]
    assert result.info["actual_k"] == 4


def test_a_penalty_too_small_for_the_count_raises():
    with pytest.raises(RuntimeError, match="budget_penalty"):
        qubo_portfolio_selection(_coins(), target_k=4, risk_aversion=500, budget_penalty=10.0)


@pytest.mark.parametrize("answer", [np.zeros(10), np.ones(10), np.full(10, 0.4), np.ones(3)])
def test_a_wrong_solver_answer_is_never_replaced(answer):
    class Fixed:
        def solve(self, Q):
            return answer

    with pytest.raises(RuntimeError, match="solver"):
        qubo_portfolio_selection(_coins(), target_k=4, solver=Fixed())


def test_invalid_requests_raise_and_a_small_universe_is_reported():
    for bad in ({"target_k": 0}, {"target_k": 2.5}, {"risk_aversion": -1}, {"budget_penalty": -1}):
        with pytest.raises(ValueError, match=next(iter(bad))):
            qubo_portfolio_selection(_coins(), **bad)
    small = {k: v for k, v in list(_coins().items())[:3]}
    info = qubo_portfolio_selection(small, target_k=5).info
    assert (info["requested_k"], info["actual_k"]) == (5, 3)
