"""Observed and latent outcomes stay separate. No model receives latent event times."""
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HORIZON = 12
FIELDS = ("asset_id", "cohort", "age", "load", "vibration", "months", "event")
EVENTS = ("censored", "failure", "retired")


@dataclass(frozen=True)
class Cohort:
    ids: np.ndarray
    cohort: np.ndarray
    x: np.ndarray
    months: np.ndarray
    event: np.ndarray

    def __len__(self):
        return len(self.ids)

    def __post_init__(self):
        n = len(self)
        if n == 0 or self.x.shape != (n, 3) or any(
            a.shape != (n,) for a in (self.ids, self.cohort, self.months, self.event)
        ):
            raise ValueError("inconsistent or empty cohort")
        if len(set(self.ids)) != n or any(not str(x).strip() for x in self.ids):
            raise ValueError("asset ids must be unique and nonempty")
        if not np.isfinite(self.x).all() or (self.x < 0).any() or (self.x[:, 1] > 1).any():
            raise ValueError("invalid features, require nonnegative values and 0 <= load <= 1")
        for a in (self.cohort, self.months, self.event):
            if not np.issubdtype(a.dtype, np.integer):
                raise ValueError("time and event fields must be integers")
        if not np.isin(self.event, [0, 1, 2]).all() or not np.isin(
            self.months, np.arange(1, HORIZON + 1)
        ).all():
            raise ValueError("invalid event or follow-up")

    def subset(self, mask):
        return Cohort(*(x[mask] for x in (self.ids, self.cohort, self.x, self.months, self.event)))

    def split(self, first_test):
        test = self.cohort >= first_test
        if not test.any() or test.all():
            raise ValueError("cutoff must leave both training and test records")
        return self.subset(~test), self.subset(test)

    def export(self, path):
        with Path(path).open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(FIELDS)
            for i in range(len(self)):
                w.writerow([self.ids[i], self.cohort[i], *self.x[i], self.months[i], EVENTS[self.event[i]]])


def load(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f)
        if tuple(r.fieldnames or ()) != FIELDS:
            raise ValueError("expected CSV header " + ",".join(FIELDS))
        rows = []
        for i, row in enumerate(r, 2):
            try:
                if None in row or any(v is None for v in row.values()):
                    raise ValueError("incorrect number of fields")
                rows.append((row["asset_id"].strip(), int(row["cohort"]),
                             [float(row[k]) for k in FIELDS[2:5]], int(row["months"]),
                             EVENTS.index(row["event"])))
            except ValueError as e:
                raise ValueError(f"invalid CSV row {i}: {e}") from e
    if not rows:
        raise ValueError("empty CSV")
    return Cohort(*(np.array(a) for a in zip(*rows)))


def generate(n=6000, seed=37):
    if n < 100:
        raise ValueError("generate at least 100 assets")
    r = np.random.default_rng(seed)
    cohorts = np.arange(n) % 10
    age, load = r.uniform(0, 15, n), r.beta(3, 2, n)
    vib = np.maximum(0, .15 * age + r.lognormal(-.35, .55, n))
    x = np.column_stack([age, load, vib])
    event = np.zeros(n, int)
    time = np.full(n, HORIZON, int)
    for t in range(1, HORIZON + 1):
        f = np.exp(-6.6 + .09 * age + 1.4 * load + .45 * vib
                   + 1.25 * ((load > .76) & (vib > 2.0)) + .07 * t)
        retire = np.exp(-6.1 + .25 * age + .06 * t - .8 * load)
        u = r.random(n) * (1 + f + retire)
        hit = (event == 0) & (u < f + retire)
        time[hit] = t
        event[hit] = np.where(u[hit] < f[hit], 1, 2)
    cutoff = np.minimum(r.geometric(.055, n), HORIZON)
    observed = Cohort(np.array([f"a{i:06d}" for i in range(n)]), cohorts, x,
                      np.minimum(cutoff, time), np.where(time <= cutoff, event, 0))
    return observed, (time.copy(), event.copy())
