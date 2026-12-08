import numpy as np

from rlpf.features import compute_raw_features, prepare_market_data, rsi


def test_rsi_bounds(prices):
    values = rsi(prices, 14).dropna().to_numpy()
    assert values.min() >= 0.0 and values.max() <= 100.0


def test_features_are_causal(prices, cfg):
    """Changing prices from row k onwards must not change features before row k."""
    k = 500
    altered = prices.copy()
    altered.iloc[k:] *= 1.7
    base = compute_raw_features(prices, cfg.features)
    changed = compute_raw_features(altered, cfg.features)
    np.testing.assert_allclose(base[:k], changed[:k], equal_nan=True)


def test_no_nans_and_splits_are_chronological(data):
    assert np.isfinite(data.features).all()
    (a0, a1), (b0, b1), (c0, c1) = (data.splits[s] for s in ("train", "val", "test"))
    assert a0 == 0 and a1 == b0 and b1 == c0 and c1 == len(data.dates)
    assert data.dates[a1 - 1] <= np.datetime64("2022-06-30")
    assert data.dates[b0] > np.datetime64("2022-06-30")


def test_normalisation_uses_train_only(prices, cfg, data):
    """Wrecking the test period must leave the normalised train features untouched."""
    altered = prices.copy()
    test_start = data.dates[data.splits["test"][0]]
    altered.loc[altered.index >= test_start] *= 25.0
    other = prepare_market_data(altered, cfg.data, cfg.features)
    lo, hi = data.splits["train"]
    np.testing.assert_allclose(data.features[lo:hi], other.features[lo:hi])
    # Train features are standardised (up to clipping).
    assert np.abs(data.features[lo:hi].mean(axis=0)).max() < 0.2
