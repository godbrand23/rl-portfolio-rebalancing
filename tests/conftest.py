import pytest

from rlpf.config import Config
from rlpf.data import make_synthetic_prices
from rlpf.features import prepare_market_data

TICKERS = ["A", "B", "C"]


@pytest.fixture(scope="session")
def cfg() -> Config:
    c = Config()
    c.data.tickers = TICKERS
    c.data.start = "2018-01-01"
    c.data.end = "2024-12-31"
    c.data.train_end = "2022-06-30"
    c.data.val_end = "2023-06-30"
    c.data.synthetic = True
    return c


@pytest.fixture(scope="session")
def prices(cfg):
    return make_synthetic_prices(cfg.data.tickers, cfg.data.start, cfg.data.end, seed=1)


@pytest.fixture(scope="session")
def data(cfg, prices):
    return prepare_market_data(prices, cfg.data, cfg.features)
