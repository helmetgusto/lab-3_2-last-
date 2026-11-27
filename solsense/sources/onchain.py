"""Ончейн-данные: DefiLlama (дневная история) и Solana JSON-RPC (снимки)."""
from __future__ import annotations

import pandas as pd

from .base import SourceError, SourceResult, http_json

LAMPORTS = 1_000_000_000


def _chart_to_df(points, metric: str) -> pd.DataFrame:
    df = pd.DataFrame(points, columns=["ts", "value"])
    df["date"] = pd.to_datetime(df["ts"].astype(int), unit="s").dt.strftime("%Y-%m-%d")
    df["metric"] = metric
    df["value"] = df["value"].astype(float)
    return df[["metric", "date", "value"]].drop_duplicates("date", keep="last")


def fetch_defillama(chain: str, protocol: str) -> SourceResult:
    """Четыре дневных ряда сети. Ошибка одного ряда не отменяет остальные."""
    frames, errors = [], []

    def attempt(metric, fn):
        try:
            frames.append(fn())
        except (SourceError, KeyError, TypeError, ValueError) as exc:
            errors.append(f"{metric}: {exc}")

    attempt("tvl", lambda: _chart_to_df(
        [[p["date"], p["tvl"]] for p in
         http_json("GET", f"https://api.llama.fi/v2/historicalChainTvl/{chain}")], "tvl"))

    attempt("fees", lambda: _chart_to_df(
        http_json("GET", f"https://api.llama.fi/summary/fees/{protocol}",
                  params={"dataType": "dailyFees"})["totalDataChart"], "fees"))

    attempt("revenue", lambda: _chart_to_df(
        http_json("GET", f"https://api.llama.fi/summary/fees/{protocol}",
                  params={"dataType": "dailyRevenue"})["totalDataChart"], "revenue"))

    attempt("dex_volume", lambda: _chart_to_df(
        http_json("GET", f"https://api.llama.fi/overview/dexs/{chain.lower()}",
                  params={"excludeTotalDataChartBreakdown": "true",
                          "excludeTotalDataChart": "false"})["totalDataChart"], "dex_volume"))

    def stables():
        raw = http_json("GET", f"https://stablecoins.llama.fi/stablecoincharts/{chain}")
        return _chart_to_df([[p["date"], (p.get("totalCirculatingUSD") or {}).get("peggedUSD", 0)]
                             for p in raw], "stablecoins")
    attempt("stablecoins", stables)

    if not frames:
        return SourceResult("defillama", False, error="; ".join(errors))
    return SourceResult("defillama", True, pd.concat(frames, ignore_index=True),
                        error="; ".join(errors))


def _rpc(url: str, method: str, params=None):
    body = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params or []}
    raw = http_json("POST", url, json_body=body)
    if "error" in raw:
        raise SourceError(f"{method}: {raw['error']}")
    return raw["result"]


def fetch_solana_rpc(url: str) -> SourceResult:
    """Текущий снимок сети прямо из блокчейна."""
    try:
        supply = _rpc(url, "getSupply", [{"excludeNonCirculatingAccountsList": True}])["value"]
        votes = _rpc(url, "getVoteAccounts")
        inflation = _rpc(url, "getInflationRate")
        perf = _rpc(url, "getRecentPerformanceSamples", [60])
    except (SourceError, KeyError, TypeError) as exc:
        return SourceResult("solana_rpc", False, error=str(exc))

    total = supply["total"] / LAMPORTS
    stakes = sorted((v["activatedStake"] / LAMPORTS for v in votes["current"]), reverse=True)
    delinquent = len(votes.get("delinquent", []))
    staked = sum(stakes)
    # коэффициент Накамото: сколько крупнейших валидаторов контролируют > 1/3 стейка
    acc, nakamoto = 0.0, 0
    for s in stakes:
        acc += s
        nakamoto += 1
        if acc > staked / 3:
            break
    secs = sum(p["samplePeriodSecs"] for p in perf) or 1
    tps_total = sum(p["numTransactions"] for p in perf) / secs
    non_vote = [p.get("numNonVoteTransactions") for p in perf]
    tps_user = (sum(non_vote) / secs) if all(x is not None for x in non_vote) else None

    data = {
        "total_supply": total,
        "circulating_supply": supply["circulating"] / LAMPORTS,
        "staked_sol": staked,
        "staking_ratio": staked / total if total else None,
        "validators_active": len(stakes),
        "validators_delinquent": delinquent,
        "nakamoto_coefficient": nakamoto,
        "inflation_rate": inflation.get("total"),
        "tps_total": tps_total,
        "tps_user": tps_user,
    }
    return SourceResult("solana_rpc", True, data)
