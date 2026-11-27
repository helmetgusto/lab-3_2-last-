"""Контроль качества данных: пропуски, устаревание, аномалии.

Каждая функция возвращает очищенные данные и список предупреждений,
которые показываются пользователю и учитываются в Confidence Score.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import config


@dataclass
class QualityReport:
    name: str
    rows: int = 0
    expected_days: int = 0
    missing_days: list[str] = field(default_factory=list)
    anomalies: list[str] = field(default_factory=list)
    last_date: str | None = None
    age_hours: float | None = None
    stale: bool = False
    warnings: list[str] = field(default_factory=list)

    @property
    def gap_share(self) -> float:
        return len(self.missing_days) / self.expected_days if self.expected_days else 1.0

    def to_dict(self) -> dict:
        return {"name": self.name, "rows": self.rows, "expected_days": self.expected_days,
                "missing_days": len(self.missing_days), "gap_share": round(self.gap_share, 4),
                "anomalies": self.anomalies, "last_date": self.last_date,
                "age_hours": None if self.age_hours is None else round(self.age_hours, 1),
                "stale": self.stale, "warnings": self.warnings}


def age_hours(last_date: str, now: datetime | None = None) -> float:
    """Возраст дневной записи: считаем от конца её дня (UTC)."""
    now = now or datetime.now(timezone.utc)
    end_of_day = pd.Timestamp(last_date, tz="UTC") + pd.Timedelta(days=1)
    return max(0.0, (now - end_of_day.to_pydatetime()).total_seconds() / 3600)


def robust_z(x: pd.Series) -> pd.Series:
    """Робастный z-счёт через медиану и MAD — устойчив к самим выбросам."""
    med = x.median()
    mad = (x - med).abs().median()
    if not mad or np.isnan(mad):
        return pd.Series(0.0, index=x.index)
    return (x - med) / (1.4826 * mad)


def check_daily_series(df: pd.DataFrame, name: str, value_col: str, start: str, end: str,
                       now: datetime | None = None, max_ffill: int = 3,
                       detect_anomalies: bool = True) -> tuple[pd.DataFrame, QualityReport]:
    """Приводит ряд к сплошному дневному календарю и проверяет его.

    * пропуски: даты без записи; короткие (≤ max_ffill дней) заполняются
      последним известным значением, длинные остаются пустыми;
    * аномалии: дневное лог-изменение с |робастный z| > ANOMALY_Z или
      неположительное значение там, где оно невозможно; аномальная точка
      заменяется предыдущим значением и попадает в отчёт;
    * устаревание: последняя дата старше STALE_HOURS.
    """
    rep = QualityReport(name=name)
    calendar = pd.date_range(start, end, freq="D").strftime("%Y-%m-%d")
    rep.expected_days = len(calendar)
    if df is None or df.empty:
        rep.missing_days = list(calendar)
        rep.warnings.append(f"{name}: нет данных за период")
        return pd.DataFrame(index=pd.Index(calendar, name="date")), rep

    d = df.copy().drop_duplicates("date", keep="last").set_index("date").sort_index()
    rep.last_date = d.index.max()
    d = d.reindex(calendar)
    d.index.name = "date"
    rep.rows = int(d[value_col].notna().sum())
    rep.missing_days = list(d.index[d[value_col].isna()])

    if detect_anomalies:
        bad_nonpos = d[value_col] <= 0
        if bad_nonpos.any():
            for day in d.index[bad_nonpos]:
                rep.anomalies.append(f"{day}: неположительное значение {d.at[day, value_col]}")
            d.loc[bad_nonpos, :] = np.nan
        logret = np.log(d[value_col]).diff()
        z = robust_z(logret.dropna())
        for day in z.index[z.abs() > config.ANOMALY_Z]:
            prev = d[value_col].shift(1).at[day]
            nxt = d[value_col].shift(-1).get(day, np.nan)
            # одиночный выброс: значение резко отклоняется и затем возвращается
            if not np.isnan(nxt) and abs(np.log(nxt / prev)) < abs(logret.at[day]) / 2:
                rep.anomalies.append(
                    f"{day}: значение {d.at[day, value_col]:.4g} отклоняется на "
                    f"{z.at[day]:.1f} σ и возвращается — заменено предыдущим")
                d.loc[day, :] = np.nan

    d = d.ffill(limit=max_ffill)
    if rep.missing_days:
        rep.warnings.append(f"{name}: пропущено дней — {len(rep.missing_days)} из {rep.expected_days}"
                            f" (короткие пропуски до {max_ffill} дн. заполнены)")
    if rep.anomalies:
        rep.warnings.append(f"{name}: найдено аномалий — {len(rep.anomalies)}")
    if rep.last_date:
        rep.age_hours = age_hours(rep.last_date, now)
        if pd.Timestamp(end) >= pd.Timestamp((now or datetime.now(timezone.utc)).date()) - pd.Timedelta(days=1):
            rep.stale = rep.age_hours > config.STALE_HOURS
        if rep.stale:
            rep.warnings.append(f"{name}: данные устарели (последняя дата {rep.last_date})")
    return d, rep


def freshness_score(reports: list[QualityReport]) -> float:
    """1 — свежее 24 ч, 0,5 — до 72 ч, 0 — старше (среднее по источникам)."""
    vals = []
    for r in reports:
        if r.age_hours is None:
            vals.append(0.0)
        elif r.age_hours <= 24:
            vals.append(1.0)
        elif r.age_hours <= 72:
            vals.append(0.5)
        else:
            vals.append(0.0)
    return float(np.mean(vals)) if vals else 0.0
