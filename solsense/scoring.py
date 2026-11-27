"""Модуль комплексной оценки: S, Confidence Score, противоречия, заключение."""
from __future__ import annotations

from itertools import combinations

import config

MODULE_NAMES = {"TA": "технический анализ", "FA": "фундаментальный анализ",
                "ON": "ончейн-анализ", "SA": "анализ настроений"}

CONFLICT_TEXT = {
    ("TA", "ON"): ("Цена и ончейн-активность движутся в разные стороны.",
                   "Если цена растёт без роста использования сети, рост может быть спекулятивным; "
                   "если активность растёт при падающей цене — рынок может недооценивать сеть."),
    ("TA", "FA"): ("Краткосрочная динамика цены не совпадает с фундаментальным состоянием.",
                   "Технический анализ отражает поведение цены за недели, фундаментальный — "
                   "долгосрочную экономику токена; расхождение типично для коррекций и перегревов."),
    ("TA", "SA"): ("Ценовая динамика расходится с информационным фоном.",
                   "Позитивные новости при падающей цене могут означать, что новости уже учтены в цене; "
                   "негатив при росте — что рынок их игнорирует."),
    ("FA", "ON"): ("Фундаментальные характеристики и текущая активность сети расходятся.",
                   "Сильная модель токена при снижении активности — сигнал проверить, временное ли это снижение."),
    ("FA", "SA"): ("Информационный фон не соответствует фундаментальному состоянию.",
                   "Настроения меняются быстрее фундаментала; возможна эмоциональная переоценка."),
    ("ON", "SA"): ("Активность сети и информационный фон расходятся.",
                   "Новостной фон может отставать от реальных данных сети или опережать их."),
}


def interpret(s: float) -> str:
    for threshold, text in config.INTERPRETATION:
        if s >= threshold:
            return text
    return config.INTERPRETATION[-1][1]


def combine(scores: dict[str, float | None], weights: dict | None = None) -> dict:
    """S = Σ w_i·score_i по рассчитанным модулям; веса нерассчитанных
    модулей перераспределяются пропорционально между остальными."""
    weights = weights or config.WEIGHTS
    avail = {k: v for k, v in scores.items() if v is not None}
    if not avail:
        return {"S": None, "used_weights": {}, "contributions": {}}
    wsum = sum(weights[k] for k in avail)
    used = {k: weights[k] / wsum for k in avail}
    contrib = {k: used[k] * avail[k] for k in avail}
    return {"S": float(sum(contrib.values())), "used_weights": used, "contributions": contrib}


def find_contradictions(scores: dict[str, float | None]) -> list[dict]:
    out = []
    for a, b in combinations(["TA", "FA", "ON", "SA"], 2):
        va, vb = scores.get(a), scores.get(b)
        if va is None or vb is None:
            continue
        if abs(va) >= config.CONTRADICTION_MIN and abs(vb) >= config.CONTRADICTION_MIN \
                and (va > 0) != (vb > 0):
            what, why = CONFLICT_TEXT[(a, b)]
            out.append({"modules": f"{a} vs {b}",
                        "text": f"{MODULE_NAMES[a].capitalize()} {va:+.0f}, {MODULE_NAMES[b]} {vb:+.0f}. {what}",
                        "why": why})
    return out


def confidence(components: dict[str, float]) -> dict:
    w = config.CONFIDENCE_WEIGHTS
    value = 100 * sum(w[k] * max(0.0, min(1.0, components.get(k, 0.0))) for k in w)
    return {"value": round(value, 1), "components": {k: round(v, 3) for k, v in components.items()}}


def verdict(S: float | None, conf: float, scores: dict) -> tuple[str, str]:
    missing = [k for k, v in scores.items() if v is None]
    if S is None or conf < config.CONFIDENCE_MIN or len(missing) >= 2:
        reason = []
        if conf < config.CONFIDENCE_MIN:
            reason.append(f"достоверность {conf:.0f}% ниже порога {config.CONFIDENCE_MIN}%")
        if len(missing) >= 2:
            reason.append("не рассчитаны модули: " + ", ".join(MODULE_NAMES[m] for m in missing))
        return "insufficient", "Недостаточно данных для комплексной оценки (" + "; ".join(reason) + ")"
    text = interpret(S)
    if conf < config.CONFIDENCE_PRELIM:
        return "preliminary", f"{text} (предварительная оценка: достоверность {conf:.0f}%)"
    return "ok", text


def conclusion(asset: str, res: dict) -> str:
    """Текстовое аналитическое заключение из результатов модулей."""
    lines = []
    sc = res["scores"]
    if res["verdict_code"] == "insufficient":
        lines.append(f"{res['verdict']}. Ниже — результаты модулей, которые удалось рассчитать.")
    else:
        lines.append(f"Интегральная оценка {asset}: S = {res['S']:+.1f} — {res['verdict']}. "
                     f"Достоверность {res['confidence']:.0f}%.")
    ta, fa, on, sa = res.get("ta"), res.get("fa"), res.get("on"), res.get("sa")
    if ta and ta.get("score") is not None:
        lines.append(f"Технический анализ ({sc['TA']:+.0f}): тренд — {ta['trend']}; "
                     + "; ".join(f"{s['name']}: {'+' if s['signal'] > 0 else '−' if s['signal'] < 0 else '0'}"
                                 for s in ta["signals"]) + ".")
    if fa and fa.get("score") is not None:
        lines.append(f"Фундаментальный анализ ({sc['FA']:+.0f}): оценено {fa['evaluated']} из 8 направлений"
                     + (f"; отрицательные: {', '.join(fa['risks'])}" if fa["risks"] else "") + ".")
    if on and on.get("score") is not None:
        ups = [m["name"] for m in on["metrics"] if m["signal"] > 0.25]
        downs = [m["name"] for m in on["metrics"] if m["signal"] < -0.25]
        lines.append(f"Ончейн-анализ ({sc['ON']:+.0f}): растут — {', '.join(ups) or 'нет'}; "
                     f"снижаются — {', '.join(downs) or 'нет'}.")
    if sa and sa.get("score") is not None:
        c = sa["counts"]
        lines.append(f"Настроения ({sc['SA']:+.0f}): {c['used']} публикаций, "
                     f"положительных {c['positive']}, нейтральных {c['neutral']}, отрицательных {c['negative']}.")
    if res["contradictions"]:
        lines.append("Противоречия: " + " ".join(c["text"] for c in res["contradictions"]))
    if res["risks"]:
        lines.append("Риски: " + "; ".join(res["risks"]) + ".")
    lines.append("Оценка носит аналитический характер и не является инвестиционной рекомендацией.")
    return "\n\n".join(lines)
