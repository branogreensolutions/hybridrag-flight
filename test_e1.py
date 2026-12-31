"""Offline checks with synthetic data only."""
import io
import json
import unittest
import zipfile

import numpy as np

import c6_learning
import p3_targets
import e1_science as e1


class ScienceTests(unittest.TestCase):
    def test_train_only(self):
        data = io.BytesIO()
        with zipfile.ZipFile(data, 'w') as z:
            z.writestr('Main/openbook.txt', '\n'.join(f'fact {i}.' for i in range(1000)))
            z.writestr('Additional/train_complete.jsonl', '\n'.join(
                json.dumps(dict(id=i, question={'stem': q}, fact1=f))
                for i, (q, f) in enumerate([('Why?', 'Fact 1'), ('WHY?', 'fact 2'),
                                           ('What?', 'unknown'), ('How?', 'fact 3')])))
            z.writestr('Additional/test_complete.jsonl', 'must never parse this')
        with zipfile.ZipFile(data) as z:
            rows, pool, skipped = e1.load(z, n=2)
        self.assertEqual({r['id'] for r in rows}, {'0', '3'})
        self.assertEqual(len(pool), 1000)
        self.assertEqual(skipped, {'unmatched_fact': 1, 'duplicate_or_empty_stem': 1})

    def test_grouped_evaluation(self):
        pool = [(str(i), f'fact {i}') for i in range(60)]
        rows = [dict(id=str(i), q=f'fact {i//2} question {i}', rel={str(i//2): 1})
                for i in range(120)]
        rng = np.random.default_rng(42)
        e1.rank(rows, pool, lambda texts: rng.normal(size=(len(texts), 8)))
        result = e1.evaluate(rows, pool)
        self.assertEqual(set(result['fold']), set(range(1, 6)))
        np.testing.assert_array_equal(result['fold'][::2], result['fold'][1::2])
        self.assertEqual(len(result['results']), 8)
        for metrics in result['results'].values():
            self.assertTrue(0 <= metrics['ndcg5'] <= metrics['hit5'] <= 1)
            self.assertEqual(sum(metrics['depths'].values()), len(rows))
        for comparison in result['joint_minus'].values():
            self.assertEqual(sum(comparison['wtl']), len(rows))

    def test_probe_depth(self):
        with self.assertRaises(ValueError):
            e1.probe([('x', 1)] * 11, [])
