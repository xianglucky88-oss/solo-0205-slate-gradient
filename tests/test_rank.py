import math
import unittest
from dataclasses import replace
from slate_gradient import Example, Row, Shard, evaluate, return_gradients, train_step
from slate_gradient.calibration import brier, top_calibration
from slate_gradient.exposure import exposure
from slate_gradient.inversions import inversions
from slate_gradient.score_center import center_scores


class RankingTests(unittest.TestCase):
    def setUp(self):
        self.rows = (Row('q','a', .5, 2), Row('q','b', 1, 0), Row('q','c', -.3, 1, 2), Row('r','a', 3, 1))

    def test_resharding_and_gradients(self):
        for kind in ('pairwise', 'listwise', 'cross_entropy'):
            with self.subTest(kind=kind):
                one = evaluate([Shard('all', self.rows)], kind)
                workers = [Shard('west', self.rows[1::2]), Shard('east', self.rows[::2])]
                self.assertEqual(evaluate(workers, kind), one)
                self.assertAlmostEqual(sum(one.gradients.values()), 0.0)
                self.assertEqual(return_gradients(workers, one.gradients)['east'][0], one.gradients['q','a'])
                h = 1e-6
                plus = (replace(self.rows[0], score=.5 + h), *self.rows[1:])
                minus = (replace(self.rows[0], score=.5 - h), *self.rows[1:])
                slope = (evaluate([Shard('p', plus)], kind).loss - evaluate([Shard('m', minus)], kind).loss) / (2*h)
                self.assertAlmostEqual(slope, one.gradients['q','a'], places=7)

    def test_nontrivial_objectives_and_metrics(self):
        pair = [Row('q','a',0,2), Row('q','b',0,0)]
        for kind in ('pairwise', 'listwise', 'cross_entropy'):
            result = evaluate([Shard('all', pair)], kind, 1)
            self.assertAlmostEqual(result.loss, math.log(2))
            self.assertEqual(result.gradients, {('q','a'): -.5, ('q','b'): .5})
            self.assertEqual(result.metrics.ndcg, 1)
        self.assertEqual(inversions(pair), (0,1,0))
        self.assertEqual(exposure(pair, {'a':'primary','b':'other'}, 1), {'primary':1})
        self.assertEqual(brier([top_calibration(pair)]), .25)
        self.assertEqual(center_scores(pair), {'a':0,'b':0})

    def test_training_and_empty_or_duplicate(self):
        step = [('a', [Example('q','a',(1,0),2)]), ('b', [Example('q','b',(0,1),0)])]
        self.assertEqual(train_step(step,(0,0),.2)[0], (.1,-.1))
        self.assertEqual(evaluate([]).loss, 0)
        with self.assertRaisesRegex(ValueError, 'duplicate item'):
            evaluate([Shard('a', self.rows), Shard('b', self.rows)])
        with self.assertRaises(ValueError):
            Row('q','i',float('nan'),0)
