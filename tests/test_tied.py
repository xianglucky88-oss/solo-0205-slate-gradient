from dataclasses import replace
from itertools import permutations, product
from math import exp, fsum, isfinite, log
from random import Random
from unittest import TestCase

from slate_gradient import (
    Example,
    Row,
    Shard,
    evaluate,
    tied_curvature,
    train_direction,
    train_step,
)
from slate_gradient.feature_pullback import parameter_gradient
from slate_gradient.linear import score
from slate_gradient.list_curvature import listwise_curvature
from slate_gradient.listwise import listwise
from slate_gradient.tied import tied


def brute_tied_loss(rows):
    ordered = sorted(rows, key=lambda row: (-row.relevance, row.item))
    groups = []
    for row in ordered:
        if groups and groups[-1][0] == row.relevance:
            groups[-1][1].append(row)
        else:
            groups.append((row.relevance, [row]))
    mass = fsum(row.weight for _, members in groups[:-1] for row in members)
    if not mass:
        return 0.0
    total = 0.0
    for choice in product(*(permutations(members) for _, members in groups)):
        seq = [row for part in choice for row in part]
        logp = 0.0
        for t, row in enumerate(seq):
            z = fsum(exp(other.score) for other in seq[t:])
            logp += row.weight * (row.score - log(z))
        total += exp(logp)
    return -log(total) / mass


def random_rows(rng, n, levels, query='q'):
    return [Row(query, f'i{j}', rng.uniform(-5, 5), rng.choice(levels), 0.5 + rng.random()) for j in range(n)]


def batch_parameter_gradient(examples, params, objective):
    ranked, features = [], {}
    for worker, entries in examples:
        rows = []
        for entry in entries:
            feature = tuple(entry.features)
            features[entry.query, entry.item] = feature
            rows.append(Row(entry.query, entry.item, score(feature, params), entry.relevance, entry.weight))
        ranked.append(Shard(worker, tuple(rows)))
    result = evaluate(ranked, objective)
    return parameter_gradient(features, result.gradients, len(params))


class TiedObjectiveTests(TestCase):
    def test_matches_brute_force_enumeration(self):
        rng = Random(7)
        for _ in range(40):
            rows = random_rows(rng, rng.randrange(2, 8), (0, 1, 2))
            self.assertAlmostEqual(tied(rows).loss, brute_tied_loss(rows), places=9)

    def test_gradient_matches_brute_force_slope(self):
        rng = Random(11)
        h = 1e-6
        for _ in range(10):
            rows = random_rows(rng, 6, (0, 1, 2))
            result = tied(rows)
            for j, row in enumerate(rows):
                plus = brute_tied_loss([*rows[:j], replace(row, score=row.score + h), *rows[j + 1:]])
                minus = brute_tied_loss([*rows[:j], replace(row, score=row.score - h), *rows[j + 1:]])
                self.assertAlmostEqual(result.gradient[row.item], (plus - minus) / (2 * h), places=4)

    def test_no_ties_matches_listwise(self):
        rng = Random(3)
        rows = [Row('q', str(i), rng.uniform(-9, 9), i, 0.25 + 2 * rng.random()) for i in range(9)]
        merged, plain = tied(rows), listwise(rows)
        self.assertEqual(merged.loss, plain.loss)
        self.assertEqual(merged.gradient, plain.gradient)
        self.assertEqual(merged.evidence_mass, plain.evidence_mass)

    def test_all_tied_is_zero(self):
        rows = [Row('q', str(i), 0.1 * i, 1, 1.0) for i in range(5)]
        result = tied(rows)
        self.assertEqual(result.loss, 0.0)
        self.assertEqual(set(result.gradient.values()), {0.0})
        self.assertEqual(result.evidence_mass, 0.0)

    def test_gradient_sums_to_zero(self):
        rng = Random(19)
        for _ in range(10):
            result = tied(random_rows(rng, 8, (0, 1, 2)))
            self.assertAlmostEqual(fsum(result.gradient.values()), 0.0, places=9)

    def test_renumbering_keeps_loss_and_gradients(self):
        rng = Random(5)
        rows = random_rows(rng, 10, (0, 1, 2))
        base = evaluate([Shard('all', rows)], 'tied')
        renamed = [replace(row, item=row.item.replace('i', 'z')) for row in rows]
        other = evaluate([Shard('all', renamed)], 'tied')
        self.assertAlmostEqual(base.loss, other.loss, places=10)
        for (query, item), value in base.gradients.items():
            self.assertAlmostEqual(value, other.gradients[query, item.replace('i', 'z')], places=10)

    def test_resharding_is_exact(self):
        rng = Random(13)
        rows = random_rows(rng, 12, (0, 1, 2))
        one = evaluate([Shard('all', rows)], 'tied')
        workers = [Shard('west', tuple(rows[1::2])), Shard('east', tuple(rows[::2]))]
        self.assertEqual(evaluate(workers, 'tied'), one)
        self.assertEqual(evaluate([Shard('solo', tuple(rows))], 'tied_listwise'), one)

    def test_group_size_limit(self):
        rows = [Row('q', str(i), 0.0, 1) for i in range(17)]
        with self.assertRaisesRegex(ValueError, 'tie group'):
            tied(rows)
        with self.assertRaisesRegex(ValueError, 'tie group'):
            evaluate([Shard('all', rows)], 'tied')

    def test_max_size_ranking(self):
        rng = Random(23)
        rows = [Row('q', str(i), rng.uniform(-3, 3), i // 16, 0.5 + rng.random()) for i in range(96)]
        result = tied(rows)
        self.assertTrue(isfinite(result.loss))
        self.assertAlmostEqual(fsum(result.gradient.values()), 0.0, places=9)

    def test_extreme_scores(self):
        rows = [Row('q', 'a', 700.0, 1, 1e-60), Row('q', 'b', -700.0, 1, 1e-60), Row('q', 'c', 0.0, 0)]
        result = tied(rows)
        self.assertTrue(isfinite(result.loss))
        self.assertTrue(all(isfinite(value) for value in result.gradient.values()))


class TiedCurvatureTests(TestCase):
    def test_matches_gradient_difference(self):
        rng = Random(17)
        rows = random_rows(rng, 9, (0, 1, 2))
        direction = {row.item: rng.uniform(-2, 2) for row in rows}
        product = tied_curvature(rows, direction)
        h = 1e-6
        plus = tied([replace(r, score=r.score + h * direction[r.item]) for r in rows])
        minus = tied([replace(r, score=r.score - h * direction[r.item]) for r in rows])
        for item in direction:
            self.assertAlmostEqual(product[item], (plus.gradient[item] - minus.gradient[item]) / (2 * h), places=5)

    def test_no_ties_matches_listwise_curvature(self):
        rows = [Row('q', str(i), (i % 5) / 3, i, 1 + i / 10) for i in range(12)]
        direction = {row.item: (-1) ** i * (i + 1) for i, row in enumerate(rows)}
        self.assertEqual(tied_curvature(rows, direction), listwise_curvature(rows, direction))

    def test_direction_validation(self):
        rows = random_rows(Random(29), 5, (0, 1))
        with self.assertRaises(ValueError):
            tied_curvature(rows, {'i0': 1.0})
        with self.assertRaises(ValueError):
            tied_curvature(rows, dict.fromkeys((row.item for row in rows), float('nan')))


class TrainDirectionTests(TestCase):
    def setUp(self):
        self.examples = [
            ('west', [Example('q', 'a', (1.0, 0.0), 2), Example('q', 'b', (0.0, 1.0), 2), Example('q', 'c', (1.0, 1.0), 0)]),
            ('east', [Example('r', 'a', (2.0, 1.0), 1), Example('r', 'b', (1.0, 2.0), 0)]),
        ]
        self.params = (0.3, -0.2)
        self.direction = (0.7, 0.4)

    def test_score_rates_and_gradient_rates(self):
        h = 1e-6
        for objective in ('pairwise', 'listwise', 'cross_entropy', 'tied'):
            with self.subTest(objective=objective):
                result = train_direction(self.examples, self.params, self.direction, objective)
                expected = {'west': (0.7, 0.4, 1.1), 'east': (1.8, 1.5)}
                for worker, rates in expected.items():
                    for got, want in zip(result.score_rates[worker], rates):
                        self.assertAlmostEqual(got, want, places=12)
                plus = batch_parameter_gradient(self.examples, [p + h * v for p, v in zip(self.params, self.direction)], objective)
                minus = batch_parameter_gradient(self.examples, [p - h * v for p, v in zip(self.params, self.direction)], objective)
                for got, p, m in zip(result.gradient_rates, plus, minus):
                    self.assertAlmostEqual(got, (p - m) / (2 * h), places=5)

    def test_resharding_keeps_directional_feedback(self):
        merged = train_direction(self.examples, self.params, self.direction, 'tied')
        split = [
            ('w1', [self.examples[0][1][0], self.examples[1][1][1]]),
            ('w2', [self.examples[0][1][1], self.examples[1][1][0]]),
            ('w3', [self.examples[0][1][2]]),
        ]
        other = train_direction(split, self.params, self.direction, 'tied')
        for got, want in zip(merged.gradient_rates, other.gradient_rates):
            self.assertAlmostEqual(got, want, places=10)
        pooled = {
            (entry.query, entry.item): rate
            for worker, entries in split
            for entry, rate in zip(entries, other.score_rates[worker])
        }
        self.assertAlmostEqual(pooled['q', 'a'], merged.score_rates['west'][0], places=12)
        self.assertAlmostEqual(pooled['r', 'b'], merged.score_rates['east'][1], places=12)

    def test_rejects_bad_direction_and_duplicates(self):
        with self.assertRaisesRegex(ValueError, 'dimension'):
            train_direction(self.examples, self.params, (1.0,), 'tied')
        with self.assertRaisesRegex(ValueError, 'finite'):
            train_direction(self.examples, self.params, (1.0, float('inf')), 'tied')
        dup = [('w', [Example('q', 'a', (1.0, 0.0), 1), Example('q', 'a', (0.0, 1.0), 0)])]
        with self.assertRaisesRegex(ValueError, 'duplicate item'):
            train_direction(dup, self.params, self.direction, 'tied')

    def test_empty_batch(self):
        result = train_direction([], self.params, self.direction, 'tied')
        self.assertEqual(result.gradient_rates, (0.0, 0.0))
        self.assertEqual(result.score_rates, {})

    def test_train_step_with_tied_objective(self):
        updated, result = train_step(self.examples, self.params, 0.1, 'tied')
        gradient = batch_parameter_gradient(self.examples, self.params, 'tied')
        for got, p, g in zip(updated, self.params, gradient):
            self.assertAlmostEqual(got, p - 0.1 * g, places=12)
        self.assertTrue(all(isfinite(p) for p in updated))
        self.assertEqual(result.loss, evaluate([Shard(w, tuple(Row(e.query, e.item, score(tuple(e.features), self.params), e.relevance, e.weight) for e in entries)) for w, entries in self.examples], 'tied').loss)
