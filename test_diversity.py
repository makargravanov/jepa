"""Round 005 checks that do not start a training batch."""

from importlib import import_module
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
import unittest

import numpy as np

from lab import diversity
from lab.multistep import objective, schedule


base = import_module('reports.r003-grid-anchor.run')
round_run = import_module('reports.r005-background-diversity.run')


class DiversityTests(unittest.TestCase):
    def test_problem_reconstructs_shared_slot_noise_and_fixed_initialization(self):
        groups, new, init = diversity.problem(35000, base.N)
        groups_again, new_again, init_again = diversity.problem(35000, base.N)
        np.testing.assert_array_equal(groups, groups_again)
        np.testing.assert_array_equal(new, new_again)
        self.assertEqual(groups.shape, (4, 4, base.N, 16))
        self.assertEqual(new.shape, (6, base.N, 16))
        for actual, repeated in zip(init, init_again, strict=True):
            np.testing.assert_array_equal(actual, repeated)

        # Removing the state mean removes each constant background; the
        # remaining position vectors and slot noise are common to all groups.
        residual = groups-groups.mean(axis=2, keepdims=True)
        self.assertEqual(residual.shape, groups.shape)
        expected = np.broadcast_to(residual[0:1], residual.shape)
        np.testing.assert_allclose(residual, expected, atol=3e-15, rtol=0)

        # Across groups, only a state-constant background offset may change.
        delta = groups-groups[0:1]
        centered_delta = delta-delta.mean(axis=2, keepdims=True)
        np.testing.assert_allclose(centered_delta, 0, atol=3e-15, rtol=0)
        self.assertFalse(np.array_equal(groups[0], groups[1]))
        self.assertFalse(np.array_equal(new[0], groups[0, 0]))
        streams = np.random.SeedSequence([35000, 5, 20261215]).spawn(5)
        position = np.random.default_rng(streams[0]).standard_normal((base.N, 16))
        backgrounds = np.random.default_rng(streams[1]).standard_normal((4, 4, 1, 16))
        noise = 0.08*np.random.default_rng(streams[2]).standard_normal((4, base.N, 16))
        np.testing.assert_array_equal(groups, position[None, None]+backgrounds+noise[None])

    def test_group_schedule_has_75_steps_per_group(self):
        for case in ('teacher4', 'rollout4'):
            np.testing.assert_array_equal(diversity.group_schedule(case, 300),
                                          np.zeros(300, dtype=int))
        for case in ('teacher16', 'rollout16'):
            indices = diversity.group_schedule(case, 300)
            np.testing.assert_array_equal(indices, np.arange(300) % 4)
            np.testing.assert_array_equal(np.bincount(indices, minlength=4), [75]*4)
        with self.assertRaises(ValueError):
            diversity.group_schedule('teacher8', 2)
        with self.assertRaises(ValueError):
            diversity.group_schedule('rollout16', -1)
        self.assertEqual(set(diversity.CASES),
                         {'teacher4', 'rollout4', 'teacher16', 'rollout16'})

    def test_objective_gradient_does_not_mutate_parameters(self):
        groups, _, params = diversity.problem(35002, base.N)
        snapshot = tuple(value.copy() for value in params)
        words = schedule(35002, 1)[0]
        loss, grads = objective(groups[0], params, base.TRANS, words, 'rollout')
        self.assertTrue(np.isfinite(loss))
        self.assertTrue(all(np.isfinite(grad).all() for grad in grads))

        rng = np.random.default_rng(99)
        for i in (0, 2, 4, 8):
            direction = rng.normal(size=params[i].shape)
            direction /= np.linalg.norm(direction)
            up = [value.copy() for value in params]
            down = [value.copy() for value in params]
            up[i] += 1e-5*direction
            down[i] -= 1e-5*direction
            numeric = (objective(groups[0], up, base.TRANS, words, 'rollout')[0] -
                       objective(groups[0], down, base.TRANS, words, 'rollout')[0])/(2e-5)
            np.testing.assert_allclose(np.sum(grads[i]*direction), numeric,
                                       atol=2e-9, rtol=2e-5)
        for actual, original in zip(params, snapshot, strict=True):
            np.testing.assert_array_equal(actual, original)

    def test_fit_keeps_adam_state_across_group_change(self):
        groups = np.array([[[10.0]], [[20.0]], [[30.0]], [[40.0]]])
        init = (np.array([1.0]),)
        original_init = init[0].copy()
        seen = []
        gradients = (np.array([1.0]), np.array([3.0]))

        def fake_objective(train, params, transitions, actions, mode):
            seen.append((train.copy(), params[0].copy(), transitions, actions, mode))
            gradient = gradients[len(seen)-1]
            return float(gradient[0]), (gradient.copy(),)

        with patch.object(diversity, 'objective', side_effect=fake_objective):
            fitted = diversity.fit(groups, init, 'transitions', ['step0', 'step1'], 'rollout16')

        self.assertEqual(len(seen), 2)
        np.testing.assert_array_equal(seen[0][0], groups[0])
        np.testing.assert_array_equal(seen[1][0], groups[1])
        self.assertEqual([row[2:] for row in seen],
                         [('transitions', 'step0', 'rollout'),
                          ('transitions', 'step1', 'rollout')])
        np.testing.assert_array_equal(seen[0][1], [1.0])

        # Independent scalar Adam calculation for gradients 1 then 3.
        first = 0.1
        second = 0.001
        x1 = 1.0-0.01*(first/(1-0.9))/(np.sqrt(second/(1-0.999))+1e-8)
        first = 0.9*first+0.1*3.0
        second = 0.999*second+0.001*3.0**2
        expected = x1-0.01*(first/(1-0.9**2))/(
            np.sqrt(second/(1-0.999**2))+1e-8)
        np.testing.assert_allclose(fitted[0], [expected], atol=1e-15, rtol=0)
        np.testing.assert_array_equal(init[0], original_init)

        # Resetting moments on the second call gives a different parameter.
        reset_x2 = x1-0.01
        self.assertGreater(abs(float(fitted[0][0])-reset_x2), 1e-5)

    def test_rank_distinguishes_global_and_within_episode_structure(self):
        z = np.array([
            [[-1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0], [-1.0, 1.0]],
            [[1.0, -1.0], [1.0, 1.0], [1.0, -1.0], [1.0, 1.0]],
        ])
        global_rank = round_run.rank(z, within=False)
        within_rank = round_run.rank(z, within=True)
        self.assertAlmostEqual(global_rank, 2.0, places=12)
        self.assertAlmostEqual(within_rank, 1.0, places=12)
        self.assertIsNone(round_run.rank(np.ones((2, 4, 2)), within=False))

    def test_run_validation_rejects_duplicate_unknown_incomplete_and_nonfinite_rows(self):
        valid = {'seed': 35000, 'case': 'teacher4', 'metrics': {'score': 0.5}}
        with self.assertRaises(ValueError):
            round_run.validate_runs([valid, valid], complete=False)
        with self.assertRaises(ValueError):
            round_run.validate_runs([dict(valid, seed=1)], complete=False)
        with self.assertRaises(ValueError):
            round_run.validate_runs([dict(valid, case='unknown')], complete=False)
        with self.assertRaises(ValueError):
            round_run.validate_runs([], complete=True)
        with self.assertRaises(ValueError):
            round_run.validate_runs([dict(valid, metrics={'score': float('nan')})],
                                    complete=False)

    def test_resume_and_archive_reject_provenance_mismatch_without_training(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            partial = Path(temp_dir)/'partial.json'
            archive = Path(temp_dir)/'archive.json'
            partial.write_text(json.dumps({'provenance': {'wrong': True}, 'runs': []}),
                               encoding='utf-8')
            archive.write_text(json.dumps({'provenance': {'wrong': True}, 'runs': []}),
                               encoding='utf-8')
            with patch.object(round_run, 'provenance', return_value={'expected': True}), \
                    patch.object(round_run, 'problem') as problem, \
                    patch.object(round_run, 'fit') as fit:
                with self.assertRaisesRegex(ValueError, 'resume provenance/config differs'):
                    round_run.run(partial)
                with self.assertRaisesRegex(ValueError, 'archived provenance differs'):
                    round_run.check_archive(archive)
                problem.assert_not_called()
                fit.assert_not_called()

    def test_complete_partial_and_existing_archive_skip_training(self):
        rows = [dict(seed=s, case=c, metrics={'transfer': 0.1}, training_seconds=0.0)
                for s in round_run.SEEDS for c in diversity.CASES]
        with tempfile.TemporaryDirectory() as directory:
            partial = Path(directory)/'partial.json'
            archive = Path(directory)/'scores.json'
            data = dict(provenance=round_run.provenance(), runs=rows)
            round_run.previous.atomic_json(partial, data)
            with patch.object(round_run, 'fit', side_effect=AssertionError('retrained')), \
                    patch.object(round_run, 'problem', side_effect=AssertionError('regenerated')):
                data = round_run.run(partial)
            round_run.previous.atomic_json(archive, data)
            args = ['run.py', '--save', '--archive', str(archive),
                    '--partial', str(Path(directory)/'absent.json')]
            with patch('sys.argv', args), patch.object(round_run, 'run',
                    side_effect=AssertionError('retrained')), patch('builtins.print'):
                round_run.main()


if __name__ == '__main__':
    unittest.main()
