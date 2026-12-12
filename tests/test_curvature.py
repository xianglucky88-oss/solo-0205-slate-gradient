from dataclasses import replace
from math import exp, fsum, log
from random import Random
from unittest import TestCase

from slate_gradient import Row, listwise_curvature
from slate_gradient.listwise import listwise
from slate_gradient.ordering import ideal
from slate_gradient.pairwise import pairwise


class SuffixObjectiveTests(TestCase):
    def test_matches_explicit_suffix_enumeration(self):
        rng = Random(13)
        rows = [Row('q', str(i), rng.uniform(-40, 40), rng.randrange(20), rng.random() + .1) for i in range(80)]
        order = ideal(rows)
        mass = fsum(row.weight for row in order[:-1])
        loss = 0.0
        gradient = dict.fromkeys((row.item for row in rows), 0.0)
        for i, selected in enumerate(order[:-1]):
            tail = order[i:]
            peak = max(row.score for row in tail)
            terms = [exp(row.score - peak) for row in tail]
            total = fsum(terms)
            fraction = selected.weight / mass
            loss += fraction * (peak - selected.score + log(total))
            gradient[selected.item] -= fraction
            for row, term in zip(tail, terms, strict=True):
                gradient[row.item] += fraction * term / total
        result = listwise(rows)
        self.assertAlmostEqual(result.loss, loss, places=12)
        self.assertEqual(result.evidence_mass, mass)
        for item in gradient:
            self.assertAlmostEqual(result.gradient[item], gradient[item], places=13)

    def test_curvature_matches_gradient_difference(self):
        rows = [Row('q', str(i), i / 5, i % 3, 1 + i / 10) for i in range(12)]
        direction = {row.item: (-1)**i * (i + 1) for i, row in enumerate(rows)}
        product = listwise_curvature(rows, direction)
        h = 1e-5
        plus, minus = (listwise([replace(r, score=r.score + sign * h * direction[r.item]) for r in rows])
                       for sign in (1, -1))
        for item in direction:
            self.assertAlmostEqual(product[item], (plus.gradient[item] - minus.gradient[item]) / (2 * h), places=8)
        self.assertAlmostEqual(fsum(product.values()), 0.0, places=14)
        self.assertTrue(all(abs(v) < 1e-14 for v in listwise_curvature(rows, dict.fromkeys(direction, 7.0)).values()))

    def test_large_margin_and_subnormal_pair_mass(self):
        rows = [Row('q', 'a', 700.0, 1, 1e-160), Row('q', 'b', 0.0, 0, 1e-160)]
        result = listwise(rows)
        self.assertGreater(result.loss, 0.0)
        self.assertEqual(result.gradient['a'], -result.gradient['b'])
        self.assertEqual(pairwise(rows).gradient, result.gradient)
        with self.assertRaises(ValueError):
            listwise_curvature(rows, {'a': 1.0})
