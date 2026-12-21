"""Scoring forecasts: error, skill against a baseline, and usefulness as an alarm."""

from __future__ import annotations

import numpy as np

from .features import LOW_OXYGEN


def mae(truth, forecast) -> float:
    return float(np.mean(np.abs(np.asarray(truth, dtype=float) - np.asarray(forecast, dtype=float))))


def skill(truth, forecast, reference) -> float:
    """Share of the reference forecast's error removed: 1 is perfect, 0 is no better, negative is worse."""
    base = mae(truth, reference)
    return float(1.0 - mae(truth, forecast) / base) if base > 0 else 0.0


def alarm_scores(truth, forecast, threshold: float = LOW_OXYGEN, alarm_at: float | None = None) -> dict:
    """Treat ``forecast < alarm_at`` as an alarm for ``truth < threshold``."""
    truth, forecast = np.asarray(truth, dtype=float), np.asarray(forecast, dtype=float)
    event = truth < threshold
    alarm = forecast < (threshold if alarm_at is None else alarm_at)
    hits = int((event & alarm).sum())
    return {"events": int(event.sum()), "alarms": int(alarm.sum()), "hits": hits,
            "recall": float(hits / event.sum()) if event.any() else float("nan"),
            "precision": float(hits / alarm.sum()) if alarm.any() else float("nan")}


def onset_recall(truth, today, score, threshold: float = LOW_OXYGEN, false_alarm_rate: float = 0.05) -> dict:
    """How many new low-oxygen episodes are caught in advance.

    An onset is a day when oxygen will be below the threshold but is not
    today. Persistence cannot see one coming, by construction. ``score`` is
    any forecast where higher means more worrying (a probability, or the
    negative of the predicted value). The alarm level is set so that only
    ``false_alarm_rate`` of the safe-and-staying-safe days raise an alarm.
    """
    truth, today, score = (np.asarray(a, dtype=float) for a in (truth, today, score))
    safe_now = today >= threshold
    onset = safe_now & (truth < threshold)
    quiet = safe_now & (truth >= threshold)
    if not onset.any() or not quiet.any():
        return {"onsets": int(onset.sum()), "recall": float("nan"), "alarm_level": float("nan"),
                "alarms_per_onset_caught": float("nan")}
    level = float(np.quantile(score[quiet], 1.0 - false_alarm_rate))
    caught = int((score[onset] > level).sum())
    false = int((score[quiet] > level).sum())
    return {"onsets": int(onset.sum()), "recall": float(caught / onset.sum()), "alarm_level": level,
            "alarms_per_onset_caught": float((caught + false) / caught) if caught else float("inf")}


def coverage(truth, lower, upper) -> float:
    truth = np.asarray(truth, dtype=float)
    return float(np.mean((truth >= np.asarray(lower)) & (truth <= np.asarray(upper))))
