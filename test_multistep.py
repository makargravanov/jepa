"""Round 004 checks; finite differences and metric oracles require no training."""

from importlib import import_module
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from lab.model import _encode
from lab.multistep import CASES, objective, prediction_loss, schedule


experiment = import_module('reports.r004-multistep.run')
base = experiment.base


class MultistepTests(unittest.TestCase):
    def test_gradient_with_blocked_moves(self):
        # Every row contains self-loops; second-depth inputs and targets repeat.
        trans = np.array([[0, 1, 0, 0], [0, 2, 1, 1], [1, 2, 2, 2]])
        rng = np.random.default_rng(57)
        z = rng.normal(size=(2, 3, 2))
        predictors = tuple(x for _ in range(4) for x in
                           (rng.normal(size=(2, 3))/2, rng.normal(size=3)/2,
                            rng.normal(size=(3, 2))/2, rng.normal(size=2)/2))
        words = np.array([[0, 0, 1, 3], [1, 0, 2, 0], [2, 3, 3, 1], [3, 2, 0, 2]])
        for case in CASES:
            _, dz, grads = prediction_loss(z, predictors, trans, words, case)
            params = (z,)+predictors
            for i, grad in enumerate((dz,)+grads):
                direction = rng.normal(size=grad.shape)
                direction /= np.linalg.norm(direction)
                up, down = list(params), list(params)
                up[i] = params[i]+1e-5*direction
                down[i] = params[i]-1e-5*direction
                numeric = (prediction_loss(up[0], up[1:], trans, words, case)[0] -
                           prediction_loss(down[0], down[1:], trans, words, case)[0])/2e-5
                np.testing.assert_allclose(np.sum(grad*direction), numeric, atol=2e-9, rtol=2e-5)

    def test_encoder_gradient(self):
        train, _, params = base.problem(52)
        words = schedule(52, steps=1)[0]
        rng = np.random.default_rng(53)
        for case in CASES:
            _, grads = objective(train, params, base.TRANS, words, case)
            for i in range(4):
                direction = rng.normal(size=params[i].shape)
                direction /= np.linalg.norm(direction)
                up, down = list(params), list(params)
                up[i] = params[i]+1e-5*direction
                down[i] = params[i]-1e-5*direction
                numeric = (objective(train, up, base.TRANS, words, case)[0] -
                           objective(train, down, base.TRANS, words, case)[0])/2e-5
                np.testing.assert_allclose(np.sum(grads[i]*direction), numeric, atol=2e-9, rtol=2e-5)

    def test_single_step_matches_existing_objective(self):
        train, _, params = base.problem(54)
        words = np.arange(4)[:, None]
        old_loss, old_grads = base.objective(train, params, 0.0, base.ANCHOR)
        for case in CASES:
            loss, grads = objective(train, params, base.TRANS, words, case)
            self.assertAlmostEqual(loss, old_loss, places=13)
            for a, b in zip(grads, old_grads, strict=True):
                np.testing.assert_allclose(a, b, atol=2e-14, rtol=0)

    def test_schedule_balance_and_reproducibility(self):
        words = schedule(56)
        np.testing.assert_array_equal(words, schedule(56))
        self.assertFalse(np.array_equal(words, schedule(57)))
        np.testing.assert_array_equal(np.sort(words, axis=1),
                                      np.broadcast_to(np.arange(4)[None, :, None], words.shape))
        self.assertGreater(len(np.unique(words.reshape(-1, 4), axis=0)), 200)

    def test_rollout_metrics_against_scalar_reference(self):
        train, _, params = base.problem(58)
        z = _encode(train, *params[:4])[0]
        predicted = base.rollouts(z, params)
        measured = experiment.horizon_errors(z, predicted)
        offset = 0
        for h in range(1, 5):
            total = []
            for wi, word in enumerate(product(range(4), repeat=h)):
                for start in range(base.N):
                    physical = start
                    state = z[:, start]
                    for action in word:
                        state = _encode(state, *params[4+4*action:8+4*action])[0]
                        physical = base.TRANS[physical, action]
                    np.testing.assert_allclose(predicted[:, start, offset+wi], state, atol=1e-13, rtol=0)
                    total.append(np.mean((state-z[:, physical])**2))
            self.assertAlmostEqual(measured['mse'][h-1], np.mean(total), places=13)
            self.assertAlmostEqual(measured['normalized_mse'][h-1],
                                   np.mean(total)/z.var(axis=1).mean(), places=13)
            offset += 4**h

    def test_exact_and_collapsed_metric_controls(self):
        self.assertEqual(len(base.TASKS), 56)
        self.assertEqual(len(base.WORDS), 340)
        z = np.eye(base.N)[None]
        exact = z[:, base.ENDS]
        errors = experiment.horizon_errors(z, exact)
        self.assertEqual(errors['mse'], [0.0]*4)
        self.assertEqual(errors['normalized_mse'], [0.0]*4)
        cost = ((exact[:, base.S]-z[:, base.G, None])**2).sum(-1)
        self.assertEqual(base.choice(cost), 1)
        zero = np.zeros_like(z)
        collapsed = experiment.horizon_errors(zero, zero[:, base.ENDS])
        self.assertEqual(collapsed['normalized_mse'], [None]*4)
        self.assertAlmostEqual(base.choice(np.zeros_like(cost)), base.SUCCESS.mean())
        self.assertEqual(base.ranking(np.zeros_like(cost)), 0.5)

    def test_resume_skips_finished_and_rejects_changed_config(self):
        metric = dict(transfer=0.1, oracle=0.2, train_rank=2.0)
        for split in ('train', 'new'):
            metric[split+'_errors'] = dict(mse=[0.1]*4, normalized_mse=[1.0]*4,
                                          within_variance=0.1)
        rows = [dict(seed=s, case=c, training_seconds=0.0, metrics=metric)
                for s in experiment.SEEDS for c in CASES]
        with TemporaryDirectory() as directory:
            path = Path(directory)/'partial.json'
            data = dict(provenance=experiment.provenance(), runs=rows)
            experiment.atomic_json(path, data)
            with patch.object(experiment, 'fit', side_effect=AssertionError('retrained')):
                result = experiment.run(path)
            self.assertEqual(len(result['runs']), 192)
            data['provenance']['config'] = dict(version=-1)
            experiment.atomic_json(path, data)
            with self.assertRaisesRegex(ValueError, 'provenance'):
                experiment.run(path)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            experiment.validate_runs(rows+[rows[0]], complete=True)
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            experiment.validate_runs(rows[:-1], complete=True)

    def test_existing_archive_never_starts_training(self):
        # A clean clone has the committed archive but no local partial file.
        with TemporaryDirectory() as directory:
            path = Path(directory)/'scores.json'
            path.write_text('{}', encoding='utf-8')
            args = ['run.py', '--save', '--archive', str(path),
                    '--partial', str(Path(directory)/'absent.json')]
            data = dict(summary={'verified': True})
            with patch('sys.argv', args), patch.object(experiment, 'run',
                    side_effect=AssertionError('retrained')), patch.object(experiment,
                    'check_archive', return_value=data) as check, patch('builtins.print'):
                experiment.main()
            check.assert_called_once_with(path)


if __name__ == '__main__':
    unittest.main()
