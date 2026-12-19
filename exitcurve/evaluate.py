"""Held-out failure risk. A retirement precludes failure and is an observed negative."""
import numpy as np

from .data import HORIZON
from .model import accumulate


def baseline(train):
    hazards = []
    for t in range(1, HORIZON + 1):
        risk = np.sum(train.months >= t)
        if not risk:
            raise ValueError(f"no reference risk set for month {t}")
        fail, retired = [np.sum((train.months == t) & (train.event == k)) / risk for k in (1, 2)]
        hazards.append([1 - fail - retired, fail, retired])
    return accumulate(np.array([hazards]))[0]


def censor_curve(months, event):
    # Events are observed through the end of month t. Censoring then removes survivors.
    at_risk = len(months)
    last = np.bincount(months, minlength=HORIZON+1)
    censor = np.bincount(months[event == 0], minlength=HORIZON+1)
    g, curve = 1., []
    for t in range(1, HORIZON+1):
        if g < 1e-8:
            raise ValueError(f"no censoring support at month {t}")
        curve.append(g)
        left = at_risk - last[t]
        if left + censor[t]:
            g *= left / (left + censor[t])
        at_risk = left
    return np.array(curve)


def labels_weights(months, event):
    g = censor_curve(months, event)
    t = np.arange(1, HORIZON+1)
    obs = months[:, None]
    known = (event[:, None] != 0) | (obs >= t)
    y = (event[:, None] == 1) & (obs <= t)
    weights = known / g[np.minimum(obs, t)-1]
    return y, weights


def paired(test, model, ref, draws, seed):
    if draws < 20:
        raise ValueError("at least 20 bootstrap draws required")
    r = np.random.default_rng(seed)
    diffs = []
    for _ in range(draws):
        ix = r.integers(0, len(test), size=len(test))
        y, w = labels_weights(test.months[ix], test.event[ix])
        diffs.append(float(np.mean(w * ((model[ix] - y)**2 - (ref - y)**2))))
    return np.quantile(diffs, [.025, .975]).tolist()


def evaluate(train, test, curves, draws=250, seed=37, truth=None):
    if curves.shape != (len(test), HORIZON, 3) or not np.isfinite(curves).all() or (
            curves < -1e-10).any() or not np.allclose(curves.sum(axis=2), 1):
        raise ValueError("invalid prediction curves")
    if (np.diff(curves[:, :, 1:], axis=1) < -1e-10).any():
        raise ValueError("incidence decreased")
    if set(train.ids) & set(test.ids) or train.cohort.max() >= test.cohort.min():
        raise ValueError("training and test cohorts must be disjoint and ordered")
    ref = baseline(train)[:, 1]
    risk = curves[:, :, 1]
    y, w = labels_weights(test.months, test.event)
    scores = (w * (risk - y)**2).mean(axis=0)
    null = (w * (ref - y)**2).mean(axis=0)
    rows = []
    for j in range(HORIZON):
        order = np.argsort(risk[:, j], kind="stable")
        groups, review = [], []
        for ix in np.array_split(order, min(10, len(test))):
            v = w[ix, j]
            observed = float(np.average(y[ix, j], weights=v)) if v.sum() else None
            groups.append(dict(n=len(ix), predicted=float(risk[ix, j].mean()), observed=observed))
        for pct in range(0, 101, 5):
            flags = risk[:, j] >= pct / 100
            hits = float(w[flags, j] @ y[flags, j].astype(float))
            missed = float(w[~flags, j] @ y[~flags, j].astype(float))
            review.append(dict(flagged=int(flags.sum()), hits=hits, missed=missed))
        rows.append(dict(month=j+1, brier=float(scores[j]), baseline=float(null[j]),
                         mean=curves[:, j, :].mean(axis=0).tolist(), calibration=groups,
                         known=int((w[:, j] > 0).sum()), review=review))
    result = dict(training=len(train), held_out=len(test), draws=draws, brier=float(scores.mean()),
                  baseline=float(null.mean()), difference=float((scores-null).mean()),
                  ci=paired(test, risk, ref, draws, seed), monthly=rows,
                  max_mass_error=float(np.max(abs(curves.sum(axis=2)-1))),
                  min_followup_probability=float(censor_curve(test.months, test.event).min()))
    if truth is not None:
        times, events = truth
        full = (events[:, None] == 1) & (times[:, None] <= np.arange(1, HORIZON+1))
        result["oracle_brier"] = float(np.mean((risk-full)**2))
        result["naive_brier"] = float(np.mean((risk-y)**2))
    return result
