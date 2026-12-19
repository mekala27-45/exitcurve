"""Discrete hazards with a shared neural network over asset-months."""
import json
from pathlib import Path

import numpy as np

from .data import HORIZON


def feature_rows(x, time, center, scale):
    z = (x - center) / scale
    return np.column_stack([z, (time - 6.5) / 6, z[:, 1] * z[:, 2]])


def forward(x, p):
    w, b, v, c = p
    h = np.tanh(x @ w + b)
    logits = h @ v + c
    logits -= logits.max(axis=1, keepdims=True)
    return h, logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))


def loss_grad(x, y, p, penalty=1e-4):
    h, logp = forward(x, p)
    index = np.arange(len(y)), y
    loss = -logp[index].mean() + .5 * penalty * sum((a*a).sum() for a in p[::2])
    dz = np.exp(logp)
    dz[index] -= 1
    dz /= len(y)
    dh = (dz @ p[2].T) * (1 - h*h)
    return float(loss), [x.T @ dh + penalty*p[0], dh.sum(0),
                         h.T @ dz + penalty*p[2], dz.sum(0)]


def expand(d, center, scale):
    i, t = np.nonzero(np.arange(1, HORIZON+1) <= d.months[:, None])
    t += 1
    return feature_rows(d.x[i], t, center, scale), np.where(t == d.months[i], d.event[i], 0)


def accumulate(prob):
    # Probability mass in each cause = survival at start times conditional hazard.
    survive = np.cumprod(prob[:, :, 0], axis=1)
    start = np.column_stack([np.ones(len(prob)), survive[:, :-1]])
    incidence = np.cumsum(start[:, :, None] * prob[:, :, 1:], axis=1)
    return np.concatenate([survive[:, :, None], incidence], axis=2)


class Model:
    def __init__(self, center, scale, params):
        self.center, self.scale, self.params = center, scale, params
        if (center.shape != (3,) or scale.shape != (3,) or (scale <= 0).any()
                or [a.shape for a in params] != [(5, 16), (16,), (16, 3), (3,)]
                or not all(np.isfinite(a).all() for a in [center, scale, *params])):
            raise ValueError("invalid model arrays")

    def predict(self, x):
        x = np.asarray(x, float)
        if x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all() or (
                x < 0).any() or (x[:, 1] > 1).any():
            raise ValueError("invalid feature matrix")
        design = feature_rows(np.repeat(x, HORIZON, axis=0),
                              np.tile(np.arange(1, HORIZON+1), len(x)), self.center, self.scale)
        _, logp = forward(design, self.params)
        return accumulate(np.exp(logp).reshape(len(x), HORIZON, 3))

    def save(self, path):
        payload = dict(version=1, center=self.center.tolist(), scale=self.scale.tolist(),
                       params=[a.tolist() for a in self.params])
        Path(path).write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")

    @classmethod
    def read(cls, path):
        a = json.loads(Path(path).read_text(encoding="utf-8"))
        if a.get("version") != 1:
            raise ValueError("unsupported model version")
        return cls(np.asarray(a["center"], float), np.asarray(a["scale"], float),
                   [np.asarray(p, float) for p in a["params"]])


def fit(d, seed=37, epochs=24):
    if epochs < 1 or len(set(d.event)) < 3:
        raise ValueError("fit requires positive epochs and all three outcome codes")
    r = np.random.default_rng(seed)
    center = d.x.mean(0)
    scale = np.maximum(d.x.std(0), 1e-6)
    x, y = expand(d, center, scale)
    params = [r.normal(0, .32, (5, 16)), np.zeros(16), r.normal(0, .12, (16, 3)),
              np.array([0., -3., -3.])]
    m, v = ([np.zeros_like(a) for a in params] for _ in range(2))
    step = 0
    loss_history = []
    for _ in range(epochs):
        perm = r.permutation(len(y))
        total = 0.
        for offset in range(0, len(y), 512):
            ix = perm[offset:offset+512]
            loss, g = loss_grad(x[ix], y[ix], params)
            step += 1
            total += len(ix) * loss
            for k in range(len(params)):
                m[k] = .9*m[k] + .1*g[k]
                v[k] = .999*v[k] + .001*g[k]**2
                params[k] -= .008 * (m[k]/(1-.9**step)) / (np.sqrt(v[k]/(1-.999**step)) + 1e-8)
        loss_history.append(total / len(y))
    return Model(center, scale, params), loss_history
