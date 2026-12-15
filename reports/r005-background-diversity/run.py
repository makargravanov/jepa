"""Round 005: fixed versus alternating backgrounds at equal predictor budget."""

import argparse
from hashlib import sha256
from importlib import import_module
import json
import os
from pathlib import Path
import platform
from time import perf_counter

for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS',
            'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np

from lab.diversity import CASES, fit, problem
from lab.model import _encode
from lab.multistep import schedule


previous = import_module('reports.r004-multistep.run')
base = previous.base
SEEDS = range(35000, 35064)
STEPS, HORIZON = 300, 4
ARCHIVE = Path(__file__).with_name('scores.json')
PARTIAL = Path('results/r005-background-diversity/partial.json')
ROOT = Path(__file__).resolve().parents[2]
SOURCES = (*previous.SOURCES, 'lab/diversity.py', 'reports/r005-background-diversity/run.py')
CONFIG = dict(version=1, seeds=list(SEEDS), cases=CASES, steps=STEPS, horizon=HORIZON,
              learning_rate=0.01, within_weight=1, cov_weight=0.1,
              data_stream=[5, 20261215], action_stream=[4, 20261215],
              shared_slot_noise=True, background_groups=4, backgrounds_per_group=4,
              bootstrap_seed=20261215, bootstrap_samples=10000,
              predictor_examples_per_update=832)


def provenance():
    return dict(config=json.loads(json.dumps(CONFIG)), source_format='utf8-lf',
                sources={s: sha256((ROOT/s).read_text(encoding='utf-8').encode('utf-8')).hexdigest()
                         for s in SOURCES},
                python=platform.python_version(), numpy=np.__version__,
                threads={key: os.environ[key] for key in
                         ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS')})


def rank(z, within):
    centered = z-z.mean(axis=1, keepdims=True) if within else z-z.mean(axis=(0, 1))
    flat = centered.reshape(-1, z.shape[-1])
    values = np.linalg.eigvalsh(flat.T @ flat / len(flat))
    values = values[values > 0]
    if values.sum() < 1e-10:
        return None
    p = values/values.sum()
    return float(np.exp(-np.sum(p*np.log(p))))


def evaluate(groups, new, params):
    result = base.evaluate(new, params)
    splits = (('first_group', groups[0]), ('other_groups', groups[1:].reshape(-1, base.N, 16)),
              ('new', new))
    for name, obs in splits:
        z = _encode(obs, *params[:4])[0]
        result[name] = dict(errors=previous.horizon_errors(z, base.rollouts(z, params)),
                            global_rank=rank(z, within=False), within_rank=rank(z, within=True))
    result['first_group_success'] = base.evaluate(groups[0], params)['unseen']
    return result


def validate_runs(runs, complete):
    keys = [(r['seed'], r['case']) for r in runs]
    allowed = {(s, c) for s in SEEDS for c in CASES}
    if len(set(keys)) != len(keys) or not set(keys) <= allowed:
        raise ValueError('duplicate or unknown seed/case in measurements')
    if complete and set(keys) != allowed:
        raise ValueError(f'incomplete measurements: {len(keys)}/{len(allowed)}')
    json.dumps(runs, allow_nan=False)


def mean_tree(rows):
    if isinstance(rows[0], dict):
        return {key: mean_tree([r[key] for r in rows]) for key in rows[0]}
    if isinstance(rows[0], list):
        return [mean_tree([r[i] for r in rows]) for i in range(len(rows[0]))]
    return None if any(r is None for r in rows) else float(np.mean(rows))


def summarize(runs):
    validate_runs(runs, complete=True)
    lookup = {(r['seed'], r['case']): r for r in runs}
    means = {case: mean_tree([lookup[s, case]['metrics'] for s in SEEDS]) for case in CASES}
    for case in CASES:
        means[case]['training_seconds'] = float(np.mean([lookup[s, case]['training_seconds']
                                                         for s in SEEDS]))
    idx = np.random.default_rng(20261215).integers(len(SEEDS), size=(10000, len(SEEDS)))
    contrasts = {
        'rollout16_minus_rollout4': {'rollout16': 1, 'rollout4': -1},
        'teacher16_minus_teacher4': {'teacher16': 1, 'teacher4': -1},
        'rollout4_minus_teacher4': {'rollout4': 1, 'teacher4': -1},
        'rollout16_minus_teacher16': {'rollout16': 1, 'teacher16': -1},
        'interaction': {'rollout16': 1, 'teacher16': -1, 'rollout4': -1, 'teacher4': 1}}
    effects = {}
    for name, coefficients in contrasts.items():
        delta = 100*np.array([sum(w*lookup[s, c]['metrics']['transfer']
                                 for c, w in coefficients.items()) for s in SEEDS])
        lo, hi = np.quantile(delta[idx].mean(1), (0.025, 0.975))
        effects[name] = dict(pp=float(delta.mean()), ci95_pp=[float(lo), float(hi)],
                             positive_seeds=int(np.sum(delta > 0)))
    primary = effects['rollout16_minus_rollout4']
    return dict(means=means, effects=effects, seeds=len(SEEDS), trainings=len(runs),
                task_pairs=len(base.TASKS), words=len(base.WORDS),
                random_success=float(base.SUCCESS.mean()),
                advance=primary['pp'] >= 5 and primary['ci95_pp'][0] > 0)


def run(partial=PARTIAL):
    expected = provenance()
    if partial.exists():
        data = json.loads(partial.read_text(encoding='utf-8'))
        if data['provenance'] != expected:
            raise ValueError('resume provenance/config differs; use a separate output path')
    else:
        data = dict(provenance=expected, runs=[])
    validate_runs(data['runs'], complete=False)
    done = {(r['seed'], r['case']) for r in data['runs']}
    for seed in SEEDS:
        missing = [c for c in CASES if (seed, c) not in done]
        if not missing:
            continue
        groups, new, init = problem(seed, base.N)
        words = schedule(seed, STEPS, HORIZON)
        for case in missing:
            started = perf_counter()
            params = fit(groups, init, base.TRANS, words, case)
            elapsed = perf_counter()-started
            metrics = evaluate(groups, new, params)
            data['runs'].append(dict(seed=seed, case=case, metrics=metrics,
                                     training_seconds=elapsed))
            previous.atomic_json(partial, data)
            print(f'{len(data["runs"]):3}/256 seed={seed} case={case} saved ({elapsed:.2f}s)',
                  flush=True)
    validate_runs(data['runs'], complete=True)
    data['summary'] = summarize(data['runs'])
    return data


def check_archive(path):
    data = json.loads(path.read_text(encoding='utf-8'))
    if data['provenance'] != provenance():
        raise ValueError('archived provenance differs from current code/environment')
    np.testing.assert_equal(summarize(data['runs']), data['summary'])
    return data


def verify():
    import unittest
    suite = unittest.defaultTestLoader.loadTestsFromNames(['test_multistep', 'test_diversity'])
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise AssertionError('round 005 verification failed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--save', action='store_true', help='train missing cases; verify existing archive')
    mode.add_argument('--check', action='store_true', help='recompute statistics; no training')
    mode.add_argument('--check-only', action='store_true', help='verify code; no training')
    parser.add_argument('--partial', type=Path, default=PARTIAL)
    parser.add_argument('--archive', type=Path, default=ARCHIVE)
    args = parser.parse_args()
    if args.check or (args.save and args.archive.exists()):
        data = check_archive(args.archive)
        print('Archived summary reproduced without training.')
    else:
        verify()
        if args.check_only:
            return
        data = run(args.partial)
        previous.atomic_json(args.archive, data)
    print(json.dumps(data['summary'], indent=2), flush=True)


if __name__ == '__main__':
    main()
