import itertools
import tempfile
import pathlib
import unittest
from unittest import mock

import numpy as np

from cri import config as C, model as M, pipeline, prices, sources

PARAMS = M.Params(np.array([[-0.04, -0.05], [0, 0], [0.03, 0.05]]), np.array([[9e-4, 4e-3]] * 3),
                  np.array([[0.8, 0.15, 0.05], [0.1, 0.8, 0.1], [0.05, 0.1, 0.85]]), np.full(3, 1 / 3))


def quote(week, provider, price, sku="H100", source="skypilot", kind="on_demand", tier="neocloud"):
    return dict(week=week, asof=week, source=source, provider=provider, tier=tier, sku=sku, item=sku,
                kind=kind, price=str(price), offers="1")


class Model(unittest.TestCase):
    def test_filter_matches_adding_up_every_possible_path(self):
        y = np.random.default_rng(1).normal(0, 0.05, (6, 2))
        y[2, 1] = np.nan
        b, total = np.exp(M.log_density(y, PARAMS)), np.zeros(3)
        for path in itertools.product(range(3), repeat=6):
            p = PARAMS.start[path[0]] * b[0, path[0]]
            for t in range(1, 6):
                p *= PARAMS.P[path[t - 1], path[t]] * b[t, path[t]]
            total[path[-1]] += p
        filt, _, ll = M.hamilton_filter(y, PARAMS)
        np.testing.assert_allclose(filt[-1], total / total.sum())
        self.assertAlmostEqual(ll, np.log(total.sum()))

    def test_missing_data_changes_nothing_but_the_transition(self):
        y = np.array([[0.05, 0.05], [np.nan, np.nan]])
        filt, _, _ = M.hamilton_filter(y, PARAMS)
        np.testing.assert_allclose(filt[1], filt[0] @ PARAMS.P)

    def test_forward_and_volatility_match_simulation(self):
        prob = np.array([0.1, 0.3, 0.6])
        x, states = M.simulate(prob, PARAMS, 13, n=200_000)
        value, mass, by_state = M.forward(prob, PARAMS, 13, 3.0)
        s = 3 * np.exp(x[:, -1])
        self.assertAlmostEqual(value, s.mean(), delta=0.01)
        for k in range(3):
            self.assertAlmostEqual(by_state[k], s[states[:, -1] == k].mean(), delta=0.03)
        self.assertAlmostEqual(value, mass @ by_state)
        self.assertAlmostEqual(M.volatility(prob, PARAMS, 13), x[:, -1].std(), delta=0.003)

    def test_recovers_known_regimes(self):
        rng = np.random.default_rng(3)
        truth = np.repeat([1, 2, 1, 0, 2, 0, 1], 60)
        weekly = PARAMS.mu[truth] / 4 + rng.normal(0, 1, (len(truth), 2)) * np.sqrt(PARAMS.var[0] / 4)
        y = M.to_steps(weekly)
        guess = M.filter_weekly(y, M.fit(y))[4:].argmax(axis=1)
        self.assertGreater((guess == truth[4:]).mean(), 0.7)

    def test_score_ends(self):
        np.testing.assert_allclose(M.score(np.eye(3)), [0, 50, 100])


class NoPeeking(unittest.TestCase):
    def test_future_data_cannot_change_the_past(self):
        y = np.random.default_rng(2).normal(0, 0.04, (62, 2))
        changed = y.copy()
        changed[58:] += 1.0
        a, b = pipeline.walk_forward(y), pipeline.walk_forward(changed)
        for (t, p, _), (_, q, _) in zip(a, b):
            if t < 58:
                np.testing.assert_array_equal(p, q)


class Prices(unittest.TestCase):
    WEEKS = ["2026-01-04", "2026-01-11", "2026-01-18"]

    def table(self, rows):
        return prices.features(rows, None)[0]

    def test_new_cheap_provider_does_not_move_the_index(self):
        rows = [quote(w, "a", 3) for w in self.WEEKS] + [quote(w, "b", 1) for w in self.WEEKS[1:]]
        self.assertEqual([r["rent_index"] for r in self.table(rows)], [100, 100, 100])

    def test_silent_provider_counts_as_unchanged(self):
        rows = [quote(self.WEEKS[0], "a", 3), quote(self.WEEKS[0], "b", 3), quote(self.WEEKS[1], "a", 3.3)]
        self.assertAlmostEqual(self.table(rows)[1]["d_rent"], np.log(1.1) / 2)

    def test_one_provider_one_vote(self):
        rows = [quote(w, "a", p, sku=s) for s in C.SKUS for w, p in zip(self.WEEKS, (3, 3.3, 3.3))]
        rows += [quote(w, "b", 3) for w in self.WEEKS]
        self.assertAlmostEqual(self.table(rows)[1]["d_rent"], np.log(1.1) / 2)

    def test_forty_gb_a100_is_excluded(self):
        self.assertIsNone(sources.canonical_sku("A100"))
        self.assertEqual(sources.canonical_sku("A100-80GB")[0], "A100")
        self.assertIsNone(sources.canonical_sku("GH200"))

    def test_catalog_price_is_per_gpu(self):
        text = ("InstanceType,AcceleratorName,AcceleratorCount,Price,SpotPrice,Region\n"
                "big,H100,8,32,8,us-east-1\ncpu,,,1,1,us-east-1\nbig,H100,8,99,99,eu-west-1\n")
        rows = sources.parse_catalog(text, "aws", __import__("datetime").date(2026, 1, 7))
        self.assertEqual({(r["kind"], r["price"], r["week"]) for r in rows},
                         {("on_demand", "4.0000", "2026-01-11"), ("spot", "1.0000", "2026-01-11")})


class Cycling(unittest.TestCase):
    def test_stepping_a_price_up_and_dropping_back_leaves_nothing_behind(self):
        weeks = list(prices.week_range("2026-01-04", "2026-04-26"))
        rows = [quote(w, p, 2.0) for w in weeks for p in ("a", "b", "c", "d")]
        for i, w in enumerate(weeks):
            top = 0 if i >= len(weeks) - 2 else (0, 0.69, 1.38)[i % 3]
            rows.append(quote(w, "cheat", 2.0 * np.exp(top)))
        table = prices.features(rows, None)[0]
        self.assertGreater(max(r["idx_H100"] or 0 for r in table), 110)
        self.assertAlmostEqual(table[-1]["idx_H100"], 100)
        self.assertAlmostEqual(table[-1]["rent_index"], 100)

    def test_a_large_real_move_is_counted_in_full_over_a_few_weeks(self):
        weeks = list(prices.week_range("2026-01-04", "2026-02-08"))
        rows = [quote(weeks[0], "a", 1.0), quote(weeks[1], "a", 4.0)]
        rows += [quote(w, "b", 2.0) for w in weeks]
        table = prices.features(rows, None)[0]
        self.assertAlmostEqual(table[1]["idx_H100"], 100 * np.exp(0.35))
        self.assertAlmostEqual(table[-1]["idx_H100"], 100 * 2)


class Publishing(unittest.TestCase):
    def test_a_published_value_is_never_rewritten(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(C, "DATA", pathlib.Path(d)):
            self.assertTrue(pipeline.publish(dict(date="2026-01-01", score="10")))
            self.assertFalse(pipeline.publish(dict(date="2026-01-01", score="99")))
            self.assertTrue(pipeline.publish(dict(date="2026-01-02", score="11")))
            self.assertEqual((pathlib.Path(d) / "published.csv").read_text().split(),
                             ["date,score", "2026-01-01,10", "2026-01-02,11"])


if __name__ == "__main__":
    unittest.main()
