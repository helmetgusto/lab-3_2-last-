"""Модуль анализа рыночных настроений.

Тональность определяется собственным словарным методом (по принципу
VADER, но со словарём криптовалютной лексики):

1. Текст = заголовок + анонс, приводится к нижнему регистру, делится на слова.
2. Каждое слово/фраза из словаря даёт вес от −3 до +3.
3. Отрицание («not», «no», «never», «fails to» …) в 3 словах перед
   словом меняет знак веса и ослабляет его (×0,7).
4. Усилители («sharply», «massive», «record» …) умножают вес на 1,5,
   ослабители («slightly», «modest») — на 0,5.
5. После «but/however» вес второй части ×1,5, первой ×0,5.
6. Сумма нормализуется: compound = x / √(x² + 15) ∈ (−1; 1).
7. compound > 0,15 — положительная, < −0,15 — отрицательная, иначе нейтральная.

Отдельно обрабатываются: дубли, реклама, ненадёжные источники («боты»),
сарказм и неоднозначность (помечаются для ручной проверки), влияние
крупных новостей (вес одной публикации ограничен).
"""
from __future__ import annotations

import math
import re
from difflib import SequenceMatcher

import numpy as np
import pandas as pd

import config

LEXICON = {
    # положительные
    "surge": 2.5, "surges": 2.5, "soar": 2.8, "soars": 2.8, "rally": 2.3, "rallies": 2.3,
    "jump": 1.8, "jumps": 1.8, "gain": 1.5, "gains": 1.5, "rise": 1.3, "rises": 1.3, "rising": 1.3,
    "climb": 1.5, "climbs": 1.5, "rebound": 1.6, "rebounds": 1.6, "recover": 1.4, "recovers": 1.4,
    "bullish": 2.5, "bull": 1.5, "breakout": 2.0, "high": 0.8, "ath": 2.5, "all-time high": 2.8,
    "record": 1.5, "growth": 1.6, "grow": 1.3, "grows": 1.3, "adoption": 1.8, "approve": 2.0,
    "approved": 2.0, "approval": 2.0, "launch": 1.0, "launches": 1.0, "partnership": 1.5,
    "integrates": 1.3, "integration": 1.2, "upgrade": 1.3, "inflows": 1.8, "inflow": 1.8,
    "accumulate": 1.5, "accumulation": 1.5, "outperform": 2.0, "outperforms": 2.0, "strong": 1.5,
    "strength": 1.4, "boost": 1.7, "boosts": 1.7, "milestone": 1.5, "success": 1.8,
    "successful": 1.8, "win": 1.6, "wins": 1.6, "profit": 1.5, "upside": 1.5, "optimism": 1.8,
    "optimistic": 1.8, "positive": 1.3, "support": 0.6, "etf": 0.8, "institutional": 0.8,
    "buy": 1.0, "buying": 1.0, "demand": 1.0, "faster": 1.0, "secure": 1.0, "innovation": 1.3,
    "expands": 1.2, "expansion": 1.2, "beats": 1.5, "upgrade goes live": 2.0, "live on mainnet": 1.8,
    # отрицательные
    "crash": -3.0, "crashes": -3.0, "plunge": -2.8, "plunges": -2.8, "dump": -2.3, "dumps": -2.3,
    "drop": -1.8, "drops": -1.8, "fall": -1.6, "falls": -1.6, "falling": -1.6, "decline": -1.6,
    "declines": -1.6, "slump": -2.2, "slumps": -2.2, "sink": -1.8, "sinks": -1.8, "tumble": -2.2,
    "tumbles": -2.2, "bearish": -2.5, "bear": -1.5, "sell-off": -2.3, "selloff": -2.3, "sell": -1.0,
    "selling": -1.0, "outflows": -1.8, "outflow": -1.8, "hack": -3.0, "hacked": -3.0,
    "exploit": -2.8, "exploited": -2.8, "outage": -2.8, "halt": -2.3, "halted": -2.3,
    "downtime": -2.5, "congestion": -1.8, "lawsuit": -2.2, "sue": -2.0, "sued": -2.0, "sec": -0.5,
    "fraud": -3.0, "scam": -3.0, "rug": -3.0, "rug pull": -3.2, "liquidation": -2.0,
    "liquidations": -2.0, "risk": -1.0, "risks": -1.0, "concern": -1.3, "concerns": -1.3,
    "fear": -1.8, "fears": -1.8, "warning": -1.6, "warns": -1.6, "weak": -1.5, "weakness": -1.5,
    "loss": -1.7, "losses": -1.7, "lose": -1.5, "loses": -1.5, "downside": -1.5, "reject": -2.0,
    "rejected": -2.0, "rejection": -2.0, "delay": -1.4, "delayed": -1.4, "ban": -2.3, "banned": -2.3,
    "vulnerability": -2.2, "bug": -1.6, "failure": -2.0, "fails": -2.0, "fail": -2.0,
    "pessimism": -1.8, "negative": -1.3, "low": -0.6, "drain": -2.2, "drained": -2.5,
    "stolen": -2.8, "attack": -2.3, "unprofitable": -1.8, "underperform": -2.0, "slashing": -1.5,
    "dilution": -1.6, "inflation": -0.8, "unlock": -0.8, "unlocks": -0.8, "bubble": -1.8,
}
NEGATIONS = {"not", "no", "never", "without", "isn't", "wasn't", "aren't", "don't", "doesn't",
             "didn't", "won't", "can't", "cannot", "nor", "fails", "failed", "unable"}
BOOSTERS = {"sharply": 1.5, "massive": 1.5, "massively": 1.5, "huge": 1.5, "record": 1.3,
            "significantly": 1.4, "strongly": 1.4, "extremely": 1.5, "biggest": 1.4, "major": 1.3}
DAMPENERS = {"slightly": 0.5, "modest": 0.5, "modestly": 0.5, "marginally": 0.5, "minor": 0.6}
CONTRAST = {"but", "however", "yet", "although", "despite"}
SARCASM_PATTERNS = [r"/s\b", r"\byeah right\b", r"\bsure,\s", r"\bwhat could go wrong\b",
                    r"\bto the moon\b.*\blol\b", r'"(great|amazing|safe|decentralized)"',
                    r"\bwhat a surprise\b", r"\bcongrats\b.*\bhack"]
AMBIGUOUS_PATTERNS = [r"\?$", r"\bcould\b", r"\bmight\b", r"\bmay\b", r"\bwill .* or\b",
                      r"\bmixed\b", r"\bvolatile\b"]
AD_PATTERNS = [r"\bsponsored\b", r"\bpress release\b", r"\bpartner content\b", r"\bpresale\b",
               r"\bgiveaway\b", r"\bclaim (your|free)\b", r"\b\d+x (gains|potential)\b",
               r"\bbuy now\b", r"\bnext 100x\b", r"\[pr\]", r"\(pr\)", r"\bpaid\b.*\bpost\b"]
TOKEN_RE = re.compile(r"[a-z][a-z0-9'\-]*")


def score_text(text: str) -> dict:
    """Возвращает compound, найденные слова и пометки сарказма/неоднозначности."""
    low = (text or "").lower()
    sarcasm = any(re.search(pt, low) for pt in SARCASM_PATTERNS)
    ambiguous = any(re.search(pt, low.strip()) for pt in AMBIGUOUS_PATTERNS)

    # фразы из нескольких слов — сначала
    hits, total = [], 0.0
    for phrase, w in LEXICON.items():
        if " " in phrase and phrase in low:
            hits.append((phrase, w)); total += w
            low = low.replace(phrase, " ")
    tokens = TOKEN_RE.findall(low)
    contrast_at = next((i for i, t in enumerate(tokens) if t in CONTRAST), None)
    for i, tok in enumerate(tokens):
        if tok not in LEXICON:
            continue
        w = LEXICON[tok]
        window = tokens[max(0, i - 3):i]
        if any(t in NEGATIONS for t in window):
            w = -w * 0.7
        for t in window:
            w *= BOOSTERS.get(t, 1.0) * DAMPENERS.get(t, 1.0)
        if contrast_at is not None:
            w *= 1.5 if i > contrast_at else 0.5
        hits.append((tok, round(w, 2)))
        total += w
    compound = total / math.sqrt(total * total + 15) if total else 0.0
    return {"compound": round(compound, 4), "hits": hits, "sarcasm": sarcasm,
            "ambiguous": ambiguous and abs(compound) < 0.5}


def label_of(compound: float, p: dict | None = None) -> str:
    p = p or config.SENTIMENT_PARAMS
    if compound > p["pos_threshold"]:
        return "positive"
    if compound < p["neg_threshold"]:
        return "negative"
    return "neutral"


def _norm_title(t: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", (t or "").lower()).strip()


def is_relevant(text: str, keywords: list[str]) -> bool:
    return any(re.search(k, text or "", flags=0 if k.isupper() or "SOL" in k else re.I)
               for k in keywords)


def source_weight(source: str, p: dict) -> float:
    s = (source or "").lower().replace(" ", "")
    trusted = any(t.replace(" ", "") in s for t in config.TRUSTED_NEWS_SOURCES)
    return p["trusted_source_weight"] if trusted else p["unknown_source_weight"]


def process(news: pd.DataFrame, keywords: list[str], p: dict | None = None) -> pd.DataFrame:
    """Фильтрация, очистка и классификация публикаций. Возвращает таблицу со статусами."""
    p = p or config.SENTIMENT_PARAMS
    if news is None or news.empty:
        return pd.DataFrame()
    df = news.copy()
    df["text"] = (df["title"].fillna("") + ". " + df["summary"].fillna("")).str.strip()
    df["relevant"] = df["text"].apply(lambda t: is_relevant(t, keywords))
    df["is_ad"] = df["text"].str.lower().apply(lambda t: any(re.search(pt, t) for pt in AD_PATTERNS))
    df = df.sort_values("published_at")

    # дубли: одинаковые или почти одинаковые заголовки (одна новость в разных СМИ)
    seen: list[str] = []
    dup = []
    for t in df["title"].map(_norm_title):
        is_dup = any(SequenceMatcher(None, t, s).ratio() >= p["duplicate_similarity"] for s in seen[-200:])
        dup.append(is_dup)
        if not is_dup:
            seen.append(t)
    df["is_duplicate"] = dup

    scores = df["text"].apply(score_text)
    df["compound"] = scores.map(lambda s: s["compound"])
    df["hits"] = scores.map(lambda s: ", ".join(f"{w}({v:+})" for w, v in s["hits"]))
    df["sarcasm"] = scores.map(lambda s: s["sarcasm"])
    df["ambiguous"] = scores.map(lambda s: s["ambiguous"])
    df["auto_label"] = df["compound"].apply(lambda c: label_of(c, p))
    # сарказм переворачивает смысл — такие тексты считаем нейтральными до ручной проверки
    df.loc[df["sarcasm"], "auto_label"] = "neutral"
    df["source_weight"] = df["source"].apply(lambda s: source_weight(s, p))
    df["used"] = df["relevant"] & ~df["is_ad"] & ~df["is_duplicate"]
    df["status"] = np.select(
        [~df["relevant"], df["is_ad"], df["is_duplicate"], df["sarcasm"], df["ambiguous"]],
        ["не о Solana", "реклама", "дубль", "сарказм → нейтр., проверить вручную",
         "неоднозначно, проверить вручную"], default="учтена")
    # итоговая метка: ручная, если есть, иначе автоматическая
    if "manual_label" in df.columns:
        df["final_label"] = df["manual_label"].where(df["manual_label"].notna(), df["auto_label"])
    else:
        df["final_label"] = df["auto_label"]
    return df.sort_values("published_at", ascending=False)


def _index(used: pd.DataFrame, p: dict) -> float | None:
    if used.empty:
        return None
    w = used["source_weight"].astype(float).copy()
    w = w * (1 + used["compound"].abs())          # сильные по тону тексты весомее
    cap = p["max_item_weight_share"] * w.sum()
    w = w.clip(upper=max(cap, 1e-9))              # одна новость не перевешивает остальные
    sign = used["final_label"].map({"positive": 1, "negative": -1, "neutral": 0})
    return float((w * sign).sum() / w.sum() * 100)


def analyze(news: pd.DataFrame, keywords: list[str], fear_greed: pd.DataFrame | None = None,
            p: dict | None = None) -> dict:
    p = p or config.SENTIMENT_PARAMS
    df = process(news, keywords, p)
    fg = None
    if fear_greed is not None and not fear_greed.empty:
        fg = {"value": float(fear_greed["value"].iloc[-1]), "label": fear_greed["label"].iloc[-1],
              "date": fear_greed["date"].iloc[-1]}
    if df.empty:
        return {"score": None, "status": "insufficient", "message": "Нет публикаций за период",
                "table": df, "fear_greed": fg, "counts": {}, "daily": pd.DataFrame()}

    used = df[df["used"]]
    counts = {"collected": int(len(df)), "relevant": int(df["relevant"].sum()),
              "ads": int(df["is_ad"].sum()), "duplicates": int(df["is_duplicate"].sum()),
              "used": int(len(used)), "flagged_manual": int((used["sarcasm"] | used["ambiguous"]).sum())}
    for lab in ("positive", "neutral", "negative"):
        counts[lab] = int((used["final_label"] == lab).sum())

    # точность автоматической классификации на вручную размеченных публикациях
    acc = None
    if "manual_label" in df.columns:
        m = df[df["manual_label"].notna() & df["used"]]
        if len(m):
            acc = {"checked": int(len(m)), "share": round(len(m) / max(1, len(used)), 3),
                   "accuracy": round(float((m["manual_label"] == m["auto_label"]).mean()), 3)}

    score = _index(used, p)
    # влияние крупных новостей: индекс без 3 самых «громких» публикаций
    top = used.reindex(used["compound"].abs().sort_values(ascending=False).index).head(3)
    score_wo_top = _index(used.drop(top.index), p) if len(used) > 3 else None

    daily = pd.DataFrame()
    if len(used):
        u = used.assign(day=used["published_at"].str[:10],
                        sign=used["final_label"].map({"positive": 1, "negative": -1, "neutral": 0}))
        daily = u.groupby("day").agg(posts=("sign", "size"), index=("sign", "mean")).reset_index()
        daily["index"] = daily["index"] * 100
        daily["index_7d"] = daily["index"].rolling(7, min_periods=1).mean()

    status, message = "ok", ""
    if len(used) < p["min_posts_hard"]:
        status, message, score = "insufficient", (
            f"Слишком мало публикаций о Solana: {len(used)} (нужно ≥ {p['min_posts_hard']}). "
            "Модуль не оценивается."), None
    elif len(used) < p["min_posts"]:
        message = (f"Публикаций {len(used)} — меньше рекомендованных {p['min_posts']}; "
                   "достоверность оценки снижена.")
    return {"score": score, "status": status, "message": message, "table": df, "counts": counts,
            "accuracy": acc, "fear_greed": fg, "daily": daily,
            "score_without_top3": score_wo_top,
            "top_events": top[["published_at", "title", "source", "compound", "final_label"]]
            .to_dict("records") if len(top) else []}
