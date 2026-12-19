import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from exitcurve.data import Cohort, generate, load
from exitcurve.evaluate import baseline, censor_curve, evaluate, labels_weights
from exitcurve.model import Model, accumulate, expand, fit, loss_grad
from exitcurve.study import linear_reference


class DataContracts(unittest.TestCase):
    def test_csv_round_trip_and_hidden_outcomes(self):
        d, _ = generate(140)
        with tempfile.TemporaryDirectory() as root:
            p = Path(root) / "fleet.csv"
            d.export(p)
            again = load(p)
            self.assertNotIn("latent", p.read_text())
        for a, b in zip(vars(d).values(), vars(again).values()):
            np.testing.assert_array_equal(a, b)

    def test_reject_duplicate_id_and_bad_time(self):
        d, _ = generate(100)
        for change in (dict(ids=np.repeat("x", len(d))), dict(months=d.months * 0),
                       dict(event=d.event + 3), dict(x=d.x * np.nan)):
            with self.assertRaises(ValueError):
                replace(d, **change)

    def test_csv_bad_input(self):
        with tempfile.TemporaryDirectory() as root:
            p = Path(root) / "bad.csv"
            for s in ("wrong,columns", "asset_id,cohort,age,load,vibration,months,event\n"
                      "a,1,2,0.3,1.2,10,unknown"):
                p.write_text(s)
                with self.assertRaises(ValueError):
                    load(p)

    def test_no_asset_crosses_split(self):
        d, _ = generate(300)
        train, test = d.split(7)
        self.assertFalse(set(train.ids) & set(test.ids))
        self.assertLess(max(train.cohort), min(test.cohort))
        with self.assertRaises(ValueError):
            d.split(0)

    def test_no_future_rows_after_exit(self):
        d = Cohort(np.array(["a","b"]), np.array([0, 0]), np.ones((2,3)),
                   np.array([1, 3]), np.array([1, 2]))
        _, y = expand(d, np.zeros(3), np.ones(3))
        np.testing.assert_array_equal(y, [1, 0, 0, 2])


class RiskMath(unittest.TestCase):
    def test_ties_and_observed_retirement(self):
        time = np.array([1, 1, 1, 12])
        event = np.array([1, 2, 0, 0])
        y, w = labels_weights(time, event)
        np.testing.assert_equal(w[:, 0], np.ones(4))
        np.testing.assert_equal(w[:, 1], [1., 1., 0., 2.])
        np.testing.assert_equal(y[:, 1], [True, False, False, False])

    def test_no_followup_is_an_error(self):
        with self.assertRaises(ValueError):
            censor_curve(np.array([2, 2]), np.array([0, 0]))

    def test_reference_cumulative_incidence(self):
        d = Cohort(np.arange(4), np.zeros(4, int), np.ones((4,3)), np.array([1,1,2,12]),
                   np.array([1,2,1,0]))
        ref = baseline(d)
        np.testing.assert_allclose(ref[0], [.5,.25,.25])
        np.testing.assert_allclose(ref[-1], [.25,.5,.25])

    def test_mass_is_conserved_when_retirement_is_certain(self):
        pred = accumulate(np.array([[[0., 0., 1.], [0., 1., 0.]]]))
        np.testing.assert_equal(pred[0, -1], [0., 0., 1.])

    def test_gradient_matches_central_difference(self):
        r = np.random.default_rng(0)
        x = r.normal(size=(9,5))
        y = np.arange(9) % 3
        p = [r.normal(size=s) for s in ((5,4),(4,),(4,3),(3,))]
        _, grad = loss_grad(x, y, p)
        h = 1e-5
        for a, g in zip(p, grad):
            for ix in np.ndindex(a.shape):
                before = a[ix]
                a[ix] = before+h
                high = loss_grad(x, y, p)[0]
                a[ix] = before-h
                low = loss_grad(x, y, p)[0]
                a[ix] = before
                self.assertAlmostEqual((high-low)/(2*h), g[ix], places=7)

    def test_no_censoring_means_unit_weights(self):
        _, w = labels_weights(np.array([3, 9, 12]), np.array([1,2,0]))
        np.testing.assert_equal(w, np.ones((3,12)))


class Integration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d, latent = generate(2200, 42)
        cls.train, cls.test = d.split(7)
        cls.truth = tuple(a[d.cohort >= 7] for a in latent)
        cls.model, cls.losses = fit(cls.train, 42, 12)
        cls.curves = cls.model.predict(cls.test.x)

    def test_reload_parity_and_invalid_input(self):
        with tempfile.TemporaryDirectory() as root:
            file = Path(root) / "model.json"
            self.model.save(file)
            np.testing.assert_allclose(Model.read(file).predict(self.test.x), self.curves)
            file.write_text('{"version":2}')
            with self.assertRaises(ValueError):
                Model.read(file)
        with self.assertRaises(ValueError):
            self.model.predict([[1, 1.5, 3]])

    def test_monotone_and_conserved(self):
        self.assertLess(self.losses[-1], self.losses[0])
        self.assertTrue((np.diff(self.curves[:,:,1:], axis=1) >= 0).all())
        np.testing.assert_allclose(self.curves.sum(2), 1., atol=1e-12)

    def test_additive_comparator_uses_no_test_labels(self):
        reference = linear_reference(self.train, self.test)
        unlabeled = replace(self.test, event=np.zeros(len(self.test), dtype=int))
        np.testing.assert_allclose(linear_reference(self.train, unlabeled), reference)
        self.assertTrue((np.diff(reference, axis=1) >= 0).all())
        self.assertTrue((reference[:, -1] <= 1).all())

    def test_beats_baseline_and_recovers_hidden_score(self):
        r = evaluate(self.train, self.test, self.curves, 40, 42, self.truth)
        self.assertLess(r["difference"], -.005)
        self.assertLess(r["ci"][1], 0.)
        self.assertLess(abs(r["brier"] - r["oracle_brier"]), .025)
        for m in r["monthly"]:
            self.assertEqual(m["review"][0]["flagged"], len(self.test))
            self.assertEqual(m["review"][-1]["flagged"], 0)

    def test_refuse_leakage_and_faulty_probability(self):
        with self.assertRaises(ValueError):
            evaluate(self.test, self.test, self.curves)
        with self.assertRaises(ValueError):
            evaluate(self.train, self.test, self.curves * .90)
