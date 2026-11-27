"""Публикации для анализа настроений: CryptoPanic, RSS криптоСМИ, Fear & Greed."""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from datetime import timezone
from email.utils import parsedate_to_datetime
from html import unescape
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import pandas as pd

import config
from .. import sentiment
from .base import SourceError, SourceResult, http_json, http_text


def _strip_html(text: str) -> str:
    return re.sub(r"\s+", " ", unescape(re.sub(r"<[^>]+>", " ", text or ""))).strip()


def _canonical_url(url: str) -> str:
    parts = urlsplit(url.strip())
    query = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True)
             if not k.lower().startswith("utm_") and k.lower() not in {"fbclid", "gclid"}]
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), ""))


def filter_relevant_news(df: pd.DataFrame, keywords: list[str]) -> pd.DataFrame:
    """Отличает криптовалюту Solana от одноимённых людей и географических названий."""
    if df.empty:
        return df
    text = df["title"].fillna("") + ". " + df["summary"].fillna("")
    relevant = text.map(lambda t: sentiment.is_relevant(t, keywords))
    homonym = text.str.contains(r"\bSolana\s+(?:Beach|Sierra)\b", case=False, regex=True)
    context = text.str.contains(
        r"\b(?:crypto\w*|blockchain|tokens?|tokeni[sz]\w*|DeFi|staking|validators?|"
        r"stablecoins?|ETFs?|Bitcoin|Ethereum|USDC|mainnet|onchain|on-chain|"
        r"DEX|wallets?|treasur\w*|protocol|transactions?|settlement|liquidity|"
        r"banks?|finance|financial|trading|trades?|price|market|payments?)\b", case=False, regex=True)
    ticker = text.str.contains(r"\b(?:SOL|Alpenglow|Firedancer)\b", regex=True)
    crypto_source = df["source"].str.contains(
        r"cointelegraph|coindesk|decrypt|the\s?block|blockworks|newsbtc|cryptoslate|"
        r"cryptobriefing|crypto briefing|the defiant", case=False, regex=True, na=False)
    return df.loc[relevant & ~homonym & (context | ticker | crypto_source)].copy()


def fetch_cryptopanic(currency: str, pages: int = 5) -> SourceResult:
    if not config.CRYPTOPANIC_API_KEY:
        return SourceResult("cryptopanic", True, pd.DataFrame())
    rows, errors = [], []
    endpoints = ["https://cryptopanic.com/api/developer/v2/posts/",
                 "https://cryptopanic.com/api/v1/posts/"]
    for endpoint in endpoints:
        url, params = endpoint, {"auth_token": config.CRYPTOPANIC_API_KEY,
                                 "currencies": currency, "public": "true"}
        try:
            for _ in range(pages):
                raw = http_json("GET", url, params=params)
                for item in raw.get("results", []):
                    src = item.get("source") or {}
                    rows.append({
                        "title": item.get("title", ""),
                        "summary": _strip_html(item.get("description", "")),
                        "url": item.get("original_url") or item.get("url", ""),
                        "source": src.get("title") or src.get("domain") or "CryptoPanic",
                        "published_at": item.get("published_at", ""),
                        "kind": item.get("kind", "news"),
                        "fetched_from": "cryptopanic",
                    })
                url, params = raw.get("next"), None
                if not url:
                    break
            if rows:
                break
        except SourceError as exc:
            errors.append(str(exc))
    if not rows:
        return SourceResult("cryptopanic", False, error="; ".join(errors) or "пустой ответ")
    return SourceResult("cryptopanic", True, pd.DataFrame(rows), error="; ".join(errors))


def parse_rss(xml_text: str, source_name: str) -> list[dict]:
    root = ET.fromstring(xml_text.encode("utf-8") if isinstance(xml_text, str) else xml_text)
    rows = []
    for item in root.iter("item"):
        def get(tag):
            el = item.find(tag)
            return el.text if el is not None and el.text else ""
        pub = get("pubDate")
        try:
            dt = parsedate_to_datetime(pub) if pub else None
            published = (dt.replace(tzinfo=dt.tzinfo or timezone.utc)
                         .astimezone(timezone.utc).isoformat()) if dt else ""
        except (TypeError, ValueError, OverflowError):
            published = ""
        source = _strip_html(get("source")) or source_name
        title = _strip_html(get("title"))
        if get("source") and title.endswith(" - " + source):
            title = title[:-(len(source) + 3)].strip()
        rows.append({
            "title": title,
            "summary": _strip_html(get("description"))[:500],
            "url": _canonical_url(get("link")),
            "source": source,
            "published_at": published,
            "kind": "news",
            "fetched_from": "rss",
        })
    return rows


def fetch_rss(feeds: dict[str, str], *, start: str | None = None,
              end: str | None = None, keywords: list[str] | None = None) -> SourceResult:
    end = end or pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d")
    start = start or (pd.Timestamp(end) - pd.Timedelta(days=90)).strftime("%Y-%m-%d")
    since = pd.Timestamp(start, tz="UTC")
    until = pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)
    rows, errors = [], []
    for name, url in feeds.items():
        try:
            if urlsplit(url).hostname == "news.google.com":
                parts = urlsplit(url)
                query = dict(parse_qsl(parts.query))
                after = (since - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
                query["q"] = (f"{query.get('q', 'Solana')} after:{after} "
                              f"before:{until.strftime('%Y-%m-%d')}")
                url = urlunsplit(parts._replace(query=urlencode(query)))
            items = parse_rss(http_text(url), name)
            if not items:
                errors.append(f"{name}: лента не содержит RSS-публикаций")
            rows.extend(items)
        except (SourceError, ET.ParseError) as exc:
            errors.append(f"{name}: {exc}")
    if not rows:
        return SourceResult("rss", False, error="; ".join(errors) or "пустые RSS-ленты")
    df = pd.DataFrame(rows)
    dates = pd.to_datetime(df["published_at"], utc=True, errors="coerce")
    valid = (dates.ge(since) & dates.lt(until) & dates.le(pd.Timestamp.now(tz="UTC"))
             & df["title"].ne("") & df["url"].str.startswith(("https://", "http://")))
    df = df.loc[valid].copy()
    df["published_at"] = dates.loc[valid].map(lambda d: d.isoformat())
    df = df.drop_duplicates("url")
    if not df.empty and keywords:
        df = filter_relevant_news(df, keywords)
        processed = sentiment.process(df, keywords)
        if not processed.empty:
            df = processed.loc[processed["used"], df.columns]
    if df.empty:
        errors.append(f"за {start} — {end} нет подходящих публикаций")
    return SourceResult("rss", True, df.reset_index(drop=True), error="; ".join(errors))


def fetch_fear_greed(limit: int = 365) -> SourceResult:
    try:
        raw = http_json("GET", "https://api.alternative.me/fng/", params={"limit": limit})
        df = pd.DataFrame(raw["data"])
        df["date"] = pd.to_datetime(df["timestamp"].astype(int), unit="s").dt.strftime("%Y-%m-%d")
        df["value"] = df["value"].astype(float)
        return SourceResult("feargreed", True,
                            df[["date", "value", "value_classification"]].sort_values("date"))
    except (SourceError, KeyError) as exc:
        return SourceResult("feargreed", False, error=str(exc))
