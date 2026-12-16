"""Round 006 checks for observation families and archived statistics."""

from importlib import import_module
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
import unittest

import numpy as np

from lab import diversity, geometry
from lab.multistep import objective, schedule


base = import_module('reports.r003-grid-anchor.run')
round_run = import_module('reports.r006-observation-diversity.run')


class GeometryTests(unittest.TestCase):
    def test_vector_problem_matches_round_005_on_shared_seeds(self):
        for seed in (36000, 36063):
            groups, new, init = geometry.problem(seed, 'vector', base.N)
            old_groups, old_new, old_init = diversity.problem(seed, base.N)
            np.testing.assert_array_equal(groups, old_groups)
            np.testing.assert_array_equal(new, old_new)
            for actual, expected in zip(init, old_init, strict=True):
                np.testing.assert_array_equal(actual, expected)

    def test_shared_parent_streams_and_family_determinism(self):
        seed = 36001
        first = geometry._base(seed, base.N)
        second = geometry._base(seed, base.N)
        for left, right in zip(first[:-1], second[:-1], strict=True):
            np.testing.assert_array_equal(left, right)
        for left, right in zip(first[-1], second[-1], strict=True):
            np.testing.assert_array_equal(left, right)

        position, backgrounds, noise, new_backgrounds, new_noise, init = first
        expected = {
            'vector': (position[None, None]+backgrounds+noise[None],
                       position+new_backgrounds+new_noise),
            'bilinear': (position[None, None]+backgrounds +
                         0.5*position[None, None]*backgrounds+noise[None],
                         position+new_backgrounds +
                         0.5*position*new_backgrounds+new_noise),
        }
        self.assertEqual(first[0].shape, (base.N, 16))
        self.assertEqual(backgrounds.shape, (4, 4, 1, 16))
        self.assertEqual(noise.shape, (4, base.N, 16))
        self.assertEqual(new_backgrounds.shape, (6, 1, 16))
        self.assertEqual(new_noise.shape, (6, base.N, 16))
        for family in ('vector', 'bilinear'):
            groups, new, params = geometry.problem(seed, family, base.N)
            np.testing.assert_array_equal(groups, expected[family][0])
            np.testing.assert_array_equal(new, expected[family][1])
            for actual, original in zip(params, init, strict=True):
                np.testing.assert_array_equal(actual, original)
            repeated = geometry.problem(seed, family, base.N)
            np.testing.assert_array_equal(groups, repeated[0])
            np.testing.assert_array_equal(new, repeated[1])
            for actual, original in zip(params, repeated[2], strict=True):
                np.testing.assert_array_equal(actual, original)
        with self.assertRaises(ValueError):
            geometry.problem(seed, 'unknown', base.N)
        with self.assertRaises(ValueError):
            geometry.problem(seed, 'vector', base.N-1)

    def test_pixel_layout_marker_and_walls(self):
        self.assertEqual(list(geometry.CELLS), list(base.CELLS))
        walls = {(r, c) for r, row in enumerate(geometry.LAYOUT)
                 for c, cell in enumerate(row) if cell == '#'}
        self.assertEqual(walls, {(1, 1), (1, 2), (2, 2)})
        self.assertEqual(geometry.FREE_PIXELS,
                         tuple(4*r+c for r, c in base.CELLS))
        self.assertEqual(geometry.WALL_PIXELS, (5, 6, 10))

        seed = 36003
        position, backgrounds, noise, new_backgrounds, new_noise, init = geometry._base(seed, base.N)
        groups, new, params = geometry.problem(seed, 'pixels', base.N)
        image = np.zeros((base.N, 16))
        image[:, list(geometry.WALL_PIXELS)] = -1.0
        image[np.arange(base.N), list(geometry.FREE_PIXELS)] = 4.0
        np.testing.assert_array_equal(groups, image[None, None]+backgrounds+noise[None])
        np.testing.assert_array_equal(new, image+new_backgrounds+new_noise)
        for actual, original in zip(params, init, strict=True):
            np.testing.assert_array_equal(actual, original)

        recovered = groups[0, 0]-backgrounds[0, 0]-noise[0]
        np.testing.assert_allclose(recovered, image, atol=1e-14, rtol=0)
        self.assertTrue(np.all(image[:, list(geometry.WALL_PIXELS)] == -1.0))
        self.assertEqual(np.count_nonzero(image == 4.0, axis=1).tolist(),
                         [1]*base.N)
        np.testing.assert_array_equal(image.sum(axis=1), np.ones(base.N))
        self.assertEqual(position.shape, (base.N, 16))

    def test_evaluate_reports_all_splits_without_training(self):
        for family in geometry.FAMILIES:
            groups, new, init = geometry.problem(36004, family, base.N)
            metrics = round_run.evaluate(groups, new, init)
            for key in ('transfer', 'unseen', 'oracle', 'ranking',
                        'oracle_ranking', 'gap', 'first_group_success'):
                self.assertTrue(np.isfinite(metrics[key]))
            self.assertAlmostEqual(metrics['first_group_success'],
                                   base.evaluate(groups[0], init)['unseen'], places=15)
            for split in ('first_group', 'other_groups', 'new'):
                part = metrics[split]
                self.assertEqual(len(part['errors']['mse']), 4)
                self.assertEqual(len(part['errors']['normalized_mse']), 4)
                self.assertTrue(np.isfinite(part['errors']['within_variance']))
                self.assertTrue(all(np.isfinite(part['errors']['mse'])))
                self.assertTrue(part['global_rank'] is not None)
                self.assertTrue(part['within_rank'] is not None)

    def test_objective_gradients_by_finite_differences_in_every_family(self):
        seed = 36005
        words = schedule(seed, 1, 4)[0]
        rng = np.random.default_rng(20261216)
        for family in geometry.FAMILIES:
            groups, _, params = geometry.problem(seed, family, base.N)
            for mode in ('teacher', 'rollout'):
                _, grads = objective(groups[0], params, base.TRANS, words, mode)
                self.assertTrue(all(np.isfinite(g).all() for g in grads))
                for i, grad in enumerate(grads):
                    direction = rng.standard_normal(params[i].shape)
                    direction /= np.linalg.norm(direction)
                    up, down = list(params), list(params)
                    up[i] = params[i]+1e-5*direction
                    down[i] = params[i]-1e-5*direction
                    numeric = (objective(groups[0], up, base.TRANS, words, mode)[0] -
                               objective(groups[0], down, base.TRANS, words, mode)[0])/2e-5
                    np.testing.assert_allclose(np.sum(grad*direction), numeric,
                                               atol=2e-9, rtol=2e-5)


class RunTests(unittest.TestCase):
    def rows(self, transfer=0.10, first=0.95):
        return [dict(seed=seed, family=family, case=case, training_seconds=0.0,
                     metrics=dict(transfer=transfer, first_group_success=first))
                for seed in round_run.SEEDS
                for family in geometry.FAMILIES
                for case in diversity.CASES]

    def test_summary_contrasts_gate_and_criteria(self):
        rows = self.rows()
        for row in rows:
            family_offset = {'vector': 0.0, 'bilinear': 0.01, 'pixels': 0.02}[row['family']]
            case_offset = {'teacher4': 0.0, 'rollout4': 0.02,
                           'teacher16': 0.06, 'rollout16': 0.10}[row['case']]
            row['metrics']['transfer'] = 0.10+family_offset+case_offset
        summary = round_run.summarize(rows)
        self.assertEqual(summary['trainings'], 768)
        self.assertEqual(summary['seeds'], 64)
        self.assertEqual(summary['task_pairs'], 56)
        self.assertEqual(summary['words'], 340)
        self.assertTrue(summary['pixel_first_group_ok'])
        self.assertTrue(summary['advance'])
        self.assertAlmostEqual(summary['means']['pixels']['rollout16']['transfer'],
                               0.10+0.02+0.10, places=12)
        expected = {
            'rollout16_minus_rollout4': 8.0,
            'teacher16_minus_teacher4': 6.0,
            'rollout4_minus_teacher4': 2.0,
            'rollout16_minus_teacher16': 4.0,
            'interaction': 2.0,
        }
        for family in geometry.FAMILIES:
            for name, value in expected.items():
                effect = summary['effects'][family][name]
                self.assertAlmostEqual(effect['pp'], value, places=10)
                self.assertAlmostEqual(effect['ci95_pp'][0], value, places=10)
                self.assertAlmostEqual(effect['ci95_pp'][1], value, places=10)
                self.assertEqual(effect['positive_seeds'], 64)

        blocked = [dict(row, metrics=dict(row['metrics'], first_group_success=0.89))
                   if row['family'] == 'pixels' and row['case'] == 'rollout4' else row
                   for row in rows]
        summary_blocked = round_run.summarize(blocked)
        self.assertFalse(summary_blocked['pixel_first_group_ok'])
        self.assertFalse(summary_blocked['advance'])

        small = self.rows()
        for row in small:
            if row['family'] == 'pixels' and row['case'] == 'rollout4':
                row['metrics']['transfer'] = 0.20
            elif row['family'] == 'pixels' and row['case'] == 'rollout16':
                row['metrics']['transfer'] = 0.24
        summary_small = round_run.summarize(small)
        self.assertAlmostEqual(
            summary_small['effects']['pixels']['rollout16_minus_rollout4']['pp'],
            4.0, places=10)
        self.assertTrue(summary_small['pixel_first_group_ok'])
        self.assertFalse(summary_small['advance'])

        noisy = self.rows()
        for row in noisy:
            if row['family'] == 'pixels' and row['case'] == 'rollout4':
                row['metrics']['transfer'] = 0.40
            elif row['family'] == 'pixels' and row['case'] == 'rollout16':
                row['metrics']['transfer'] = 0.90 if row['seed'] % 2 == 0 else 0.02
        summary_noisy = round_run.summarize(noisy)
        primary = summary_noisy['effects']['pixels']['rollout16_minus_rollout4']
        self.assertAlmostEqual(primary['pp'], 6.0, places=10)
        self.assertLess(primary['ci95_pp'][0], 0.0)
        self.assertGreater(primary['ci95_pp'][1], 5.0)
        self.assertTrue(summary_noisy['pixel_first_group_ok'])
        self.assertFalse(summary_noisy['advance'])

    def test_run_validation_rejects_duplicate_unknown_incomplete_and_nonfinite_rows(self):
        valid = {'seed': 36000, 'family': 'vector', 'case': 'teacher4',
                 'metrics': {'transfer': 0.5}}
        with self.assertRaises(ValueError):
            round_run.validate_runs([valid, valid], complete=False)
        with self.assertRaises(ValueError):
            round_run.validate_runs([dict(valid, family='unknown')], complete=False)
        with self.assertRaises(ValueError):
            round_run.validate_runs([dict(valid, case='unknown')], complete=False)
        with self.assertRaises(ValueError):
            round_run.validate_runs([dict(valid, seed=1)], complete=False)
        with self.assertRaises(ValueError):
            round_run.validate_runs([], complete=True)
        with self.assertRaises(ValueError):
            round_run.validate_runs([dict(valid, metrics={'transfer': float('nan')})],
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
        rows = self.rows()
        with tempfile.TemporaryDirectory() as directory:
            partial = Path(directory)/'partial.json'
            archive = Path(directory)/'scores.json'
            data = dict(provenance=round_run.provenance(), runs=rows)
            round_run.previous.previous.atomic_json(partial, data)
            with patch.object(round_run, 'fit', side_effect=AssertionError('retrained')), \
                    patch.object(round_run, 'problem', side_effect=AssertionError('regenerated')):
                data = round_run.run(partial)
            self.assertEqual(data['summary']['trainings'], 768)
            round_run.previous.previous.atomic_json(archive, data)
            args = ['run.py', '--save', '--archive', str(archive),
                    '--partial', str(Path(directory)/'absent.json')]
            with patch('sys.argv', args), patch.object(
                    round_run, 'run', side_effect=AssertionError('retrained')), \
                    patch('builtins.print'):
                round_run.main()


if __name__ == '__main__':
    unittest.main()
