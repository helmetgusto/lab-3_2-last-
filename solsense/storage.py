"""Модуль хранения данных (SQLite).

Сырые данные хранятся с отметкой источника и времени получения,
поэтому любой прошлый расчёт можно повторить на тех же данных.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS prices (
    symbol TEXT, date TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL,
    source TEXT, fetched_at TEXT, PRIMARY KEY (symbol, date));
CREATE TABLE IF NOT EXISTS onchain_series (
    asset TEXT, metric TEXT, date TEXT, value REAL, source TEXT, fetched_at TEXT,
    PRIMARY KEY (asset, metric, date));
CREATE TABLE IF NOT EXISTS onchain_snapshots (
    asset TEXT, metric TEXT, date TEXT, value REAL, source TEXT, fetched_at TEXT,
    PRIMARY KEY (asset, metric, date));
CREATE TABLE IF NOT EXISTS fundamentals (
    asset TEXT, fetched_at TEXT, source TEXT, data_json TEXT);
CREATE TABLE IF NOT EXISTS news (
    id TEXT PRIMARY KEY, asset TEXT, title TEXT, summary TEXT, url TEXT, source TEXT,
    published_at TEXT, kind TEXT, fetched_from TEXT, fetched_at TEXT,
    manual_label TEXT);
CREATE TABLE IF NOT EXISTS fear_greed (date TEXT PRIMARY KEY, value REAL, label TEXT);
CREATE TABLE IF NOT EXISTS fetch_log (
    ts TEXT, source TEXT, ok INTEGER, message TEXT);
CREATE TABLE IF NOT EXISTS analysis_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, asset TEXT,
    period_start TEXT, period_end TEXT, mode TEXT,
    ta REAL, fa REAL, onc REAL, sa REAL, s REAL, confidence REAL, verdict TEXT,
    params_json TEXT, result_json TEXT);
"""


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Storage:
    def __init__(self, path: str | Path | None = None):
        self.path = str(path or config.DB_PATH)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.executescript(SCHEMA)

    # ------------------------------------------------------------ запись
    def log_fetch(self, source: str, ok: bool, message: str = "") -> None:
        self.conn.execute("INSERT INTO fetch_log VALUES (?,?,?,?)",
                          (now_iso(), source, int(ok), message[:1000]))
        self.conn.commit()

    def save_prices(self, symbol: str, df: pd.DataFrame, source: str, fetched_at: str) -> int:
        rows = [(symbol, r.date, r.open, r.high, r.low, r.close, r.volume, source, fetched_at)
                for r in df.itertuples()]
        self.conn.executemany("INSERT OR REPLACE INTO prices VALUES (?,?,?,?,?,?,?,?,?)", rows)
        self.conn.commit()
        return len(rows)

    def save_onchain_series(self, asset: str, df: pd.DataFrame, source: str, fetched_at: str) -> int:
        rows = [(asset, r.metric, r.date, r.value, source, fetched_at) for r in df.itertuples()]
        self.conn.executemany("INSERT OR REPLACE INTO onchain_series VALUES (?,?,?,?,?,?)", rows)
        self.conn.commit()
        return len(rows)

    def save_onchain_snapshot(self, asset: str, data: dict, source: str, fetched_at: str) -> None:
        date = fetched_at[:10]
        rows = [(asset, k, date, float(v), source, fetched_at)
                for k, v in data.items() if isinstance(v, (int, float))]
        self.conn.executemany("INSERT OR REPLACE INTO onchain_snapshots VALUES (?,?,?,?,?,?)", rows)
        self.conn.commit()

    def save_fundamentals(self, asset: str, data: dict, source: str, fetched_at: str) -> None:
        self.conn.execute("INSERT INTO fundamentals VALUES (?,?,?,?)",
                          (asset, fetched_at, source, json.dumps(data, ensure_ascii=False)))
        self.conn.commit()

    @staticmethod
    def news_id(title: str, url: str) -> str:
        return hashlib.sha1(f"{title.strip().lower()}|{url.strip()}".encode()).hexdigest()[:16]

    def save_news(self, asset: str, df: pd.DataFrame, fetched_at: str) -> int:
        n = 0
        for r in df.itertuples():
            cur = self.conn.execute(
                "INSERT OR IGNORE INTO news (id, asset, title, summary, url, source, published_at,"
                " kind, fetched_from, fetched_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (self.news_id(r.title, r.url), asset, r.title, r.summary, r.url, r.source,
                 r.published_at, r.kind, r.fetched_from, fetched_at))
            n += cur.rowcount
        self.conn.commit()
        return n

    def set_manual_label(self, news_id: str, label: str | None) -> None:
        self.conn.execute("UPDATE news SET manual_label=? WHERE id=?", (label, news_id))
        self.conn.commit()

    def save_fear_greed(self, df: pd.DataFrame) -> None:
        self.conn.executemany("INSERT OR REPLACE INTO fear_greed VALUES (?,?,?)",
                              [(r.date, r.value, r.value_classification) for r in df.itertuples()])
        self.conn.commit()

    def save_run(self, run: dict) -> int:
        cur = self.conn.execute(
            "INSERT INTO analysis_runs (created_at, asset, period_start, period_end, mode, ta, fa,"
            " onc, sa, s, confidence, verdict, params_json, result_json)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (run["created_at"], run["asset"], run["period_start"], run["period_end"], run["mode"],
             run["scores"].get("TA"), run["scores"].get("FA"), run["scores"].get("ON"),
             run["scores"].get("SA"), run["S"], run["confidence"], run["verdict"],
             json.dumps(run["params"], ensure_ascii=False),
             json.dumps(run, ensure_ascii=False, default=str)))
        self.conn.commit()
        return cur.lastrowid

    # ------------------------------------------------------------ чтение
    def _df(self, sql: str, params=()) -> pd.DataFrame:
        return pd.read_sql_query(sql, self.conn, params=params)

    def load_prices(self, symbol: str, start: str | None = None, end: str | None = None) -> pd.DataFrame:
        sql, params = "SELECT * FROM prices WHERE symbol=?", [symbol]
        if start:
            sql += " AND date>=?"; params.append(start)
        if end:
            sql += " AND date<=?"; params.append(end)
        return self._df(sql + " ORDER BY date", params)

    def load_onchain_series(self, asset: str, start: str | None = None, end: str | None = None) -> pd.DataFrame:
        sql, params = "SELECT * FROM onchain_series WHERE asset=?", [asset]
        if start:
            sql += " AND date>=?"; params.append(start)
        if end:
            sql += " AND date<=?"; params.append(end)
        return self._df(sql + " ORDER BY metric, date", params)

    def load_onchain_snapshots(self, asset: str, end: str | None = None) -> pd.DataFrame:
        sql, params = "SELECT * FROM onchain_snapshots WHERE asset=?", [asset]
        if end:
            sql += " AND date<=?"; params.append(end)
        return self._df(sql + " ORDER BY metric, date", params)

    def load_latest_fundamentals(self, asset: str, end: str | None = None) -> dict | None:
        sql, params = "SELECT * FROM fundamentals WHERE asset=?", [asset]
        if end:  # снимок, сделанный не позже следующего дня после конца периода
            limit = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
            sql += " AND substr(fetched_at,1,10)<=?"; params.append(limit)
        row = self.conn.execute(sql + " ORDER BY fetched_at DESC LIMIT 1", params).fetchone()
        if not row:
            return None
        data = json.loads(row[3])
        data["_fetched_at"], data["_source"] = row[1], row[2]
        return data

    def load_news(self, asset: str, start: str | None = None, end: str | None = None) -> pd.DataFrame:
        sql, params = "SELECT * FROM news WHERE asset=?", [asset]
        if start:
            sql += " AND substr(published_at,1,10)>=?"; params.append(start)
        if end:
            sql += " AND substr(published_at,1,10)<=?"; params.append(end)
        return self._df(sql + " ORDER BY published_at DESC", params)

    def load_fear_greed(self, start: str | None = None, end: str | None = None) -> pd.DataFrame:
        sql, params = "SELECT * FROM fear_greed WHERE 1=1", []
        if start:
            sql += " AND date>=?"; params.append(start)
        if end:
            sql += " AND date<=?"; params.append(end)
        return self._df(sql + " ORDER BY date", params)

    def load_fetch_log(self, limit: int = 50) -> pd.DataFrame:
        return self._df("SELECT * FROM fetch_log ORDER BY ts DESC LIMIT ?", (limit,))

    def last_fetch_time(self, source: str) -> str | None:
        row = self.conn.execute(
            "SELECT ts FROM fetch_log WHERE source=? AND ok=1 ORDER BY ts DESC LIMIT 1",
            (source,)).fetchone()
        return row[0] if row else None

    def load_runs(self, asset: str | None = None) -> pd.DataFrame:
        sql = ("SELECT id, created_at, asset, period_start, period_end, mode, ta, fa, onc AS 'on',"
               " sa, s, confidence, verdict FROM analysis_runs")
        params: list = []
        if asset:
            sql += " WHERE asset=?"; params.append(asset)
        return self._df(sql + " ORDER BY id DESC", params)

    def load_run(self, run_id: int) -> dict | None:
        row = self.conn.execute("SELECT result_json FROM analysis_runs WHERE id=?", (run_id,)).fetchone()
        return json.loads(row[0]) if row else None
