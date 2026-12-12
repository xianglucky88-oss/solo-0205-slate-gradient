import math
import unittest

from slate_gradient import Example, Row, Shard, evaluate, train_step


def extreme_examples():
    return [
        Example('q1', 'a', (-1e308,), 2), Example('q1', 'b', (1e308,), 0),
        Example('q2', 'c', (0.0,), 2), Example('q2', 'd', (0.0,), 0),
    ]


def partition(examples, assignment):
    groups = {}
    for example, slot in zip(examples, assignment):
        groups.setdefault(slot, []).append(example)
    return [(f'w{slot}', groups[slot]) for slot in sorted(groups)]


class OverflowStepTests(unittest.TestCase):
    def test_finite_step_with_overflowing_query_loss_is_delivered(self):
        # One query's loss overflows (score gap -2e308), yet the batch loss
        # (1e308) and the updated parameter (-5e307) are finite.
        updated, result = train_step(partition(extreme_examples(), [0, 0, 1, 1]), (1.0,), 0.5)
        self.assertEqual(updated, (-5e307,))
        self.assertEqual(result.loss, 1e308)
        self.assertEqual(result.per_query_loss['q1'], float('inf'))
        self.assertEqual(result.per_query_loss['q2'], math.log(2))
        self.assertEqual(
            result.gradients,
            {('q1', 'a'): -0.5, ('q1', 'b'): 0.5, ('q2', 'c'): -0.25, ('q2', 'd'): 0.25},
        )
        self.assertTrue(all(math.isfinite(v) for v in (
            result.metrics.ndcg, result.metrics.mrr, result.metrics.precision, result.metrics.recall)))

    def test_delivered_for_each_objective(self):
        for kind in ('pairwise', 'listwise', 'cross_entropy'):
            with self.subTest(kind=kind):
                updated, result = train_step(partition(extreme_examples(), [0, 0, 1, 1]), (1.0,), 0.5, kind)
                self.assertEqual(updated, (-5e307,))
                self.assertEqual(result.loss, 1e308)
                self.assertEqual(result.per_query_loss['q1'], float('inf'))

    def test_resharding_and_rebatching_do_not_change_results(self):
        examples = extreme_examples()
        base = None
        for assignment in ([0, 0, 0, 0], [0, 0, 1, 1], [0, 1, 0, 1], [2, 1, 0, 2]):
            for kind in ('pairwise', 'listwise', 'cross_entropy'):
                outcome = train_step(partition(examples, assignment), (1.0,), 0.5, kind)
                if base is None:
                    base = outcome
                else:
                    self.assertEqual(outcome, base)

    def test_query_loss_rescued_when_share_keeps_it_finite(self):
        # Pair difference overflows, but the weighted query loss is finite.
        rows = (Row('q', 'a', -1.7e308, 2), Row('q', 'b', 1.7e308, 1), Row('q', 'c', 0.0, 0))
        result = evaluate([Shard('s', rows)])
        self.assertAlmostEqual(result.loss, 1.7e308, delta=1.7e308 * 1e-12 + 1e-12)
        self.assertEqual(result.per_query_loss['q'], result.loss)

    def test_batch_loss_overflow_rejects_step(self):
        step = [('w', [Example('q', 'a', (-1e308,), 2), Example('q', 'b', (1e308,), 0)])]
        with self.assertRaises(ValueError):
            train_step(step, (1.0,), 0.5)
        result = evaluate([Shard('w', (Row('q', 'a', -1e308, 2), Row('q', 'b', 1e308, 0)))])
        self.assertEqual(result.loss, float('inf'))

    def test_parameter_overflow_rejects_step(self):
        step = [('w', [Example('q', 'a', (1e308,), 2), Example('q', 'b', (0.0,), 0)])]
        with self.assertRaisesRegex(ValueError, 'step overflow'):
            train_step(step, (0.0,), 1e308)

    def test_gradient_overflow_rejects_step(self):
        step = [('w', [Example('q', 'a', (-1.7976931348623157e308,), 2),
                       Example('q', 'b', (1.7976931348623157e308,), 0)])]
        with self.assertRaisesRegex(ValueError, 'step overflow'):
            train_step(step, (0.5,), 0.5)


if __name__ == '__main__':
    unittest.main()
