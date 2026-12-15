"""Numerical reference cases for portfolio selection and factor attribution."""

import numpy as np
import pytest
from cpz_quant.portfolio.factors import rolling_factor_exposure
from cpz_quant.portfolio.preselection import select_k_extremes


@pytest.mark.parametrize("highest", [True, False])
def test_select_no_assets(highest):
    data = {"A": [1., 2.], "B": [2., 3.]}
    assert select_k_extremes(data, k=0, highest=highest) == {}
    assert list(select_k_extremes(data, k=1, highest=highest)) == (["B"] if highest else ["A"])


@pytest.mark.parametrize("k", [-1, 0.1, True])
def test_asset_count_must_be_nonnegative_integer(k):
    with pytest.raises(ValueError, match="k"):
        select_k_extremes({"A": [1., 2.]}, k=k)


def test_each_asset_and_factor_share_the_last_date():
    factors = np.random.default_rng(42).normal(size=(300, 2))
    result = rolling_factor_exposure(
        {"new": factors[-200:, 0].tolist(), "old": factors[:, 1].tolist()},
        {"f": factors[:, 0].tolist(), "g": factors[-260:, 1].tolist()},
        window=60,
    )
    for asset, periods, f, g in [("new", 141, 1, 0), ("old", 201, 0, 1)]:
        assert result[asset]["f"] == pytest.approx([f] * periods)
        assert result[asset]["g"] == pytest.approx([g] * periods)


def test_missing_or_unidentifiable_factors_raise():
    y = {"stock": [2., 3., 4.]}
    for data in [{}, {"x": []}, {"x": [1., np.nan, 2.]}, {"x": [0., 0., 0.]}]:
        with pytest.raises(ValueError, match="factor"):
            rolling_factor_exposure(y, data, window=2)
    with pytest.raises(ValueError, match="window"):
        rolling_factor_exposure(y, y, window=0)
