"""Compare two trained estimators with the population curve on fresh simulated cohorts."""
import argparse
import json
from pathlib import Path

import numpy as np

from .data import HORIZON, generate
from .evaluate import baseline, labels_weights
from .model import accumulate, expand, feature_rows, fit


def linear_reference(train, test):
    """Reference-class multinomial logit with a small ridge penalty, fitted by Newton steps."""
    center = train.x.mean(0)
    scale = np.maximum(train.x.std(0), 1e-6)
    raw, y = expand(train, center, scale)
    # Exclude the interaction. This comparator fits additive main effects.
    x = np.column_stack((np.ones(len(raw)), raw[:, :4]))
    labels = np.eye(3)[y][:, 1:]
    w = np.zeros((5, 2))
    ridge = np.diag([0., .5, .5, .5, .5])

    def prob(design):
        logits = np.column_stack([np.zeros(len(design)), design @ w])
        a = np.exp(logits - logits.max(axis=1, keepdims=True))
        return a / a.sum(axis=1, keepdims=True)

    for _ in range(40):
        p = prob(x)[:, 1:]
        gradient = x.T @ (p - labels) + ridge @ w
        blocks = []
        for a in range(2):
            row = []
            for b in range(2):
                weight = p[:, a] * (int(a == b) - p[:, b])
                row.append(x.T @ (weight[:, None] * x) + ridge * int(a == b))
            blocks.append(row)
        step = np.linalg.solve(np.block(blocks), gradient.T.ravel()).reshape(2, 5).T
        w -= step
        if np.max(abs(step)) < 1e-7:
            break
    else:
        raise ArithmeticError("reference model did not converge")
    design = feature_rows(np.repeat(test.x, HORIZON, axis=0),
                          np.tile(np.arange(1, HORIZON+1), len(test)), center, scale)
    pred = prob(np.column_stack((np.ones(len(design)), design[:, :4])))
    return accumulate(pred.reshape(len(test), HORIZON, 3))[:, :, 1]


def run(seed, count=6000):
    data, (times, events) = generate(count, seed)
    train, test = data.split(7)
    risk = fit(train, seed)[0].predict(test.x)[:, :, 1]
    additive = linear_reference(train, test)
    ref = baseline(train)[:, 1]
    y, w = labels_weights(test.months, test.event)
    actual = (events[:, None] == 1) & (times[:, None] <= np.arange(1, HORIZON+1))
    target = actual[data.cohort >= 7]

    def score(p):
        return float(np.mean(w * (p-y)**2))

    return dict(seed=seed, train=len(train), test=len(test), population=score(ref),
                additive=score(additive), network=score(risk),
                full_followup=float(np.mean((risk-target)**2)),
                naive=float(np.mean((risk-y)**2)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("out/study.json"))
    a = p.parse_args()
    runs = [run(i) for i in (37, 41, 53, 67, 79)]
    means = {k: float(np.mean([r[k] for r in runs]))
             for k in ("population", "additive", "network", "full_followup", "naive")}
    result = dict(runs=runs, means=means,
                  lower_error_than_additive=sum(r["network"] < r["additive"] for r in runs))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
