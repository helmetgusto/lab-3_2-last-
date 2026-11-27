"""Рыночные данные: Binance (основной) и CoinGecko (резерв + токеномика)."""
from __future__ import annotations

import pandas as pd

import config
from .base import SourceError, SourceResult, http_json

BINANCE_HOSTS = [
    "https://api.binance.com",
    "https://data-api.binance.vision",  # публичное зеркало рыночных данных
]


def fetch_binance_klines(symbol: str, limit: int = 1000) -> SourceResult:
    """Дневные свечи: дата, open, high, low, close, volume (в базовой монете)."""
    errors = []
    for host in BINANCE_HOSTS:
        try:
            raw = http_json("GET", f"{host}/api/v3/klines",
                            params={"symbol": symbol, "interval": "1d", "limit": limit})
            df = pd.DataFrame(raw, columns=[
                "open_time", "open", "high", "low", "close", "volume", "close_time",
                "quote_volume", "trades", "taker_base", "taker_quote", "ignore"])
            df["date"] = pd.to_datetime(df["open_time"], unit="ms").dt.strftime("%Y-%m-%d")
            for col in ["open", "high", "low", "close", "volume"]:
                df[col] = df[col].astype(float)
            df = df[["date", "open", "high", "low", "close", "volume"]]
            # последняя свеча ещё не закрыта — оставляем, но она пересчитается при обновлении
            return SourceResult("binance", True, df)
        except SourceError as exc:
            errors.append(str(exc))
    return SourceResult("binance", False, error="; ".join(errors))


def _cg_headers() -> dict:
    return {"x-cg-demo-api-key": config.COINGECKO_API_KEY} if config.COINGECKO_API_KEY else {}


def fetch_coingecko_history(coin_id: str, days: int = 365) -> SourceResult:
    """Резервный источник цены: только close и объём (без high/low)."""
    try:
        raw = http_json("GET", f"https://api.coingecko.com/api/v3/coins/{coin_id}/market_chart",
                        params={"vs_currency": "usd", "days": days, "interval": "daily"},
                        headers=_cg_headers())
        prices = pd.DataFrame(raw["prices"], columns=["ts", "close"])
        vols = pd.DataFrame(raw["total_volumes"], columns=["ts", "volume_usd"])
        df = prices.merge(vols, on="ts")
        df["date"] = pd.to_datetime(df["ts"], unit="ms").dt.strftime("%Y-%m-%d")
        df = df.drop_duplicates("date", keep="last")
        df["open"] = df["high"] = df["low"] = df["close"]
        df["volume"] = df["volume_usd"] / df["close"]  # приводим к объёму в монетах
        return SourceResult("coingecko", True, df[["date", "open", "high", "low", "close", "volume"]])
    except (SourceError, KeyError) as exc:
        return SourceResult("coingecko", False, error=str(exc))


def fetch_coingecko_fundamentals(coin_id: str) -> SourceResult:
    """Цена, Market Cap, FDV, предложение — для фундаментального анализа."""
    try:
        raw = http_json("GET", f"https://api.coingecko.com/api/v3/coins/{coin_id}",
                        params={"localization": "false", "tickers": "false",
                                "community_data": "false", "developer_data": "false",
                                "sparkline": "false"},
                        headers=_cg_headers())
        md = raw["market_data"]
        data = {
            "price_usd": md["current_price"].get("usd"),
            "market_cap_usd": md["market_cap"].get("usd"),
            "fdv_usd": (md.get("fully_diluted_valuation") or {}).get("usd"),
            "circulating_supply": md.get("circulating_supply"),
            "total_supply": md.get("total_supply"),
            "max_supply": md.get("max_supply"),
            "change_24h_pct": md.get("price_change_percentage_24h"),
            "change_7d_pct": md.get("price_change_percentage_7d"),
            "change_30d_pct": md.get("price_change_percentage_30d"),
            "last_updated": md.get("last_updated") or raw.get("last_updated"),
        }
        return SourceResult("coingecko", True, data)
    except (SourceError, KeyError, TypeError) as exc:
        return SourceResult("coingecko", False, error=str(exc))
