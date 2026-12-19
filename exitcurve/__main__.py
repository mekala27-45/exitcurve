import argparse
import json
from pathlib import Path

from .data import generate, load
from .evaluate import evaluate
from .model import Model, fit


def main():
    p = argparse.ArgumentParser(description="Estimate failure risk before retirement.")
    p.add_argument("--csv", type=Path)
    p.add_argument("--cutoff", type=int, default=7)
    p.add_argument("--assets", type=int, default=6000)
    p.add_argument("--seed", type=int, default=37)
    p.add_argument("--draws", type=int, default=250)
    p.add_argument("--out", type=Path, default=Path("out"))
    p.add_argument("--score", type=float, nargs=3, metavar=("AGE", "LOAD", "VIBRATION"))
    p.add_argument("--model", type=Path)
    a = p.parse_args()
    try:
        if a.score is not None:
            if a.model is None:
                p.error("--score requires --model")
            print(json.dumps(Model.read(a.model).predict([a.score])[0].tolist(), allow_nan=False))
            return
        if a.model:
            p.error("--model applies only to --score")
        truth = None
        if a.csv:
            d = load(a.csv)
        else:
            d, latent = generate(a.assets, a.seed)
            truth = tuple(x[d.cohort >= a.cutoff] for x in latent)
        train, test = d.split(a.cutoff)
        m, losses = fit(train, a.seed)
        curves = m.predict(test.x)
        result = evaluate(train, test, curves, a.draws, a.seed, truth)
        result.update(losses=losses, seed=a.seed, cutoff=a.cutoff, synthetic=truth is not None)
        payload = json.dumps(result, allow_nan=False, indent=2)
        page = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
        a.out.mkdir(parents=True, exist_ok=True)
        if truth is not None:
            d.export(a.out / "observed.csv")
        m.save(a.out / "model.json")
        (a.out / "metrics.json").write_text(payload+"\n", encoding="utf-8")
        # Keep individual records out of imported reports, even if IDs are innocuous.
        fleet = []
        if truth is not None:
            fleet = [dict(id=str(asset), features=features.round(3).tolist(),
                          risk=curve[:, 1:].round(6).tolist())
                     for asset, features, curve in zip(test.ids, test.x, curves)]
        report = json.dumps(dict(result, fleet=fleet), allow_nan=False, separators=(",", ":"))
        (a.out / "exitcurve.html").write_text(page.replace("__DATA__", report), encoding="utf-8")
        print(json.dumps({k: v for k, v in result.items() if k not in ("losses", "monthly")}, indent=2))
    except (ValueError, OSError, KeyError, TypeError, AttributeError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
