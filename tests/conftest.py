"""Общие тестовые данные.

Это СИНТЕТИЧЕСКИЕ данные, сгенерированные с фиксированным seed: они
нужны только для проверки логики без интернета и не являются реальными
рыночными данными.
"""
from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from solsense.storage import Storage  # noqa: E402

END = "2026-11-20"
START = "2026-08-23"           # 90 дней
NOW = datetime(2026, 11, 21, 12, 0, tzinfo=timezone.utc)


def make_prices(days=400, end=END, seed=1, drift=0.001, start_price=100.0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range(end=end, periods=days, freq="D")
    rets = rng.normal(drift, 0.03, days)
    close = start_price * np.exp(np.cumsum(rets))
    high = close * (1 + rng.uniform(0, 0.03, days))
    low = close * (1 - rng.uniform(0, 0.03, days))
    open_ = np.r_[close[0], close[:-1]]
    vol = rng.uniform(1e6, 2e6, days)
    return pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "open": open_, "high": high,
                         "low": low, "close": close, "volume": vol})


def make_onchain(days=400, end=END, trend=0.002):
    dates = pd.date_range(end=end, periods=days, freq="D").strftime("%Y-%m-%d")
    rows = []
    base = {"tvl": 9e9, "fees": 2e6, "revenue": 1e6, "dex_volume": 3e9, "stablecoins": 1.2e10}
    for metric, b in base.items():
        vals = b * np.exp(trend * np.arange(days))
        rows += [{"metric": metric, "date": d, "value": v} for d, v in zip(dates, vals)]
    return pd.DataFrame(rows)


NEWS = [
    ("Solana price surges as ETF inflows hit record", "Cointelegraph"),
    ("Solana network activity soars after Alpenglow upgrade goes live", "The Block"),
    ("SOL rallies 12% as institutional demand grows", "CoinDesk"),
    ("Solana DEX volume climbs to new high", "Decrypt"),
    ("Solana validators approve faster disinflation", "The Block"),
    ("Major exchange integrates Solana payments", "Cointelegraph"),
    ("Solana stablecoin supply grows strongly", "Blockworks"),
    ("SOL breakout: analysts see upside", "CoinDesk"),
    ("Solana adoption expands in Asia", "Decrypt"),
    ("Solana outperforms Ethereum this week", "Cointelegraph"),
    ("Solana price drops as market sell-off deepens", "CoinDesk"),
    ("Solana DeFi protocol hacked, $20M stolen", "The Block"),
    ("SOL falls below support amid liquidations", "Cointelegraph"),
    ("Concerns grow over Solana validator profitability", "Blockworks"),
    ("Solana outage fears return after congestion", "Decrypt"),
    ("Solana memecoin volume declines sharply", "CoinDesk"),
    ("Solana Foundation publishes quarterly report", "Decrypt"),
    ("Solana developers hold conference in Lisbon", "Cointelegraph"),
    ("What is Solana? A beginner's guide", "CoinDesk"),
    ("Solana wallet adds new interface", "The Block"),
    ("Solana price analysis: SOL trades sideways", "Cointelegraph"),
    ("Solana network not affected by outage, team says", "Decrypt"),
    ("SOL could rise or fall after FOMC, traders say?", "CoinDesk"),
    ("Solana is so \"decentralized\" lol, yeah right", "randomblog"),
    ("Buy now: next 100x Solana presale token", "promo-site"),
    ("Solana price surges as ETF inflows hit record!", "CryptoDaily"),
    ("Bitcoin hits new high", "CoinDesk"),
    ("Ethereum upgrade delayed", "Decrypt"),
    ("Solana gains as Firedancer client expands", "Blockworks"),
    ("Solana TVL rebounds strongly", "The Block"),
    ("Solana fees reach record despite low prices", "Cointelegraph"),
    ("SOL slightly lower, but buyers return", "CoinDesk"),
    ("Solana staking yields fall after vote", "Blockworks"),
    ("Solana ecosystem fund launches", "Decrypt"),
    ("Solana sees record ETF inflows for third week", "CoinDesk"),
    ("Solana payments integration boosts adoption", "The Block"),
    ("SOL weak as risk-off mood spreads", "Cointelegraph"),
    ("Solana NFT market slumps", "Decrypt"),
    ("Solana upgrade improves network speed", "Blockworks"),
    ("Solana co-founder warns about inflation risks", "The Block"),
]


def make_news(end=END, days=80):
    rows = []
    for i, (title, src) in enumerate(NEWS):
        d = (pd.Timestamp(end) - pd.Timedelta(days=(i * 2) % days)).strftime("%Y-%m-%dT10:00:00+00:00")
        rows.append({"title": title, "summary": "", "url": f"https://example.com/{i}",
                     "source": src, "published_at": d, "kind": "news", "fetched_from": "rss"})
    return pd.DataFrame(rows)


def fill_store(store: Storage, *, prices=True, onchain=True, news=True, rpc=True, market=True,
               fetched_at="2026-11-21T08:00:00+00:00"):
    if prices:
        store.save_prices("SOL", make_prices(), "binance", fetched_at)
        store.save_prices("BTC", make_prices(seed=7, start_price=60000), "binance", fetched_at)
    if onchain:
        store.save_onchain_series("SOL", make_onchain(), "defillama", fetched_at)
    if rpc:
        for k, date in enumerate(["2026-11-05", "2026-11-12", "2026-11-20"]):
            store.save_onchain_snapshot("SOL", {
                "total_supply": 610e6, "circulating_supply": 520e6, "staked_sol": 400e6 + k * 5e6,
                "staking_ratio": (400e6 + k * 5e6) / 610e6, "validators_active": 1000 + k * 10,
                "nakamoto_coefficient": 19, "inflation_rate": 0.0356, "tps_total": 3500,
                "tps_user": 900 + k * 50}, "solana_rpc", f"{date}T08:00:00+00:00")
    if market:
        store.save_fundamentals("SOL", {
            "price_usd": 150.0, "market_cap_usd": 78e9, "fdv_usd": 92e9,
            "circulating_supply": 520e6, "total_supply": 610e6, "max_supply": None,
            "change_24h_pct": 1.0}, "coingecko", fetched_at)
    if news:
        store.save_news("SOL", make_news(), fetched_at)


@pytest.fixture
def store():
    s = Storage(":memory:")
    yield s
    s.conn.close()
