"""Round 004: four-step prediction with resumable seed-by-case measurements."""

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

from lab.model import _encode
from lab.multistep import CASES, fit, schedule


base = import_module('reports.r003-grid-anchor.run')
SEEDS = range(34000, 34064)
STEPS, HORIZON = 300, 4
ARCHIVE = Path(__file__).with_name('scores.json')
PARTIAL = Path('results/r004-multistep/partial.json')
ROOT = Path(__file__).resolve().parents[2]
SOURCES = ('lab/multistep.py', 'lab/model.py', 'lab/loss.py',
           'reports/r003-grid-reset/run.py', 'reports/r003-grid-anchor/run.py',
           'reports/r004-multistep/run.py')
CONFIG = dict(version=1, seeds=list(SEEDS), cases=list(CASES), steps=STEPS,
              horizon=HORIZON, learning_rate=0.01, within_weight=1, cov_weight=0.1,
              schedule_stream=[4, 20261215], bootstrap_seed=20261215,
              bootstrap_samples=10000, tiny_variance=1e-12,
              predictor_examples_per_update=4*4*4*base.N)


def provenance():
    # Universal newline decoding makes fingerprints portable across Git
    # checkouts with LF and CRLF, without ignoring any code differences.
    return dict(config=CONFIG, source_format='utf8-lf',
                sources={s: sha256((ROOT/s).read_text(encoding='utf-8').encode('utf-8')).hexdigest()
                                       for s in SOURCES},
                python=platform.python_version(), numpy=np.__version__,
                threads={key: os.environ[key] for key in
                         ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS')})


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    temp.replace(path)


def horizon_errors(z, predicted, ends=base.ENDS):
    """Uniform MSE over backgrounds, starts and all words at each depth."""
    variance = float(z.var(axis=1).mean())
    offset = 0
    mse = []
    for depth in range(1, HORIZON+1):
        count = 4**depth
        exact = z[:, ends[:, offset:offset+count]]
        mse.append(float(np.mean((predicted[:, :, offset:offset+count]-exact)**2)))
        offset += count
    if offset != predicted.shape[2]:
        raise ValueError('unexpected rollout length')
    return dict(mse=mse, within_variance=variance,
                normalized_mse=[x/variance if variance > CONFIG['tiny_variance'] else None
                                for x in mse])


def effective_rank(z):
    flat = z.reshape(-1, z.shape[-1])
    centered = flat-flat.mean(0)
    values = np.linalg.eigvalsh(centered.T @ centered / len(flat))
    values = values[values > 0]
    if values.sum() < 1e-10:
        return None
    p = values/values.sum()
    return float(np.exp(-np.sum(p*np.log(p))))


def evaluate(train, new, params):
    result = base.evaluate(new, params)
    train_z, new_z = [_encode(x, *params[:4])[0] for x in (train, new)]
    for name, z in (('train', train_z), ('new', new_z)):
        result[name+'_errors'] = horizon_errors(z, base.rollouts(z, params))
        result[name+'_rank'] = effective_rank(z)
    result['train_success'] = base.evaluate(train, params)['unseen']
    return result


def validate_runs(runs, complete):
    keys = [(r['seed'], r['case']) for r in runs]
    allowed = {(s, c) for s in SEEDS for c in CASES}
    if len(set(keys)) != len(keys) or not set(keys) <= allowed:
        raise ValueError('duplicate or unknown seed/case in measurements')
    if complete and set(keys) != allowed:
        raise ValueError(f'incomplete measurements: {len(keys)}/{len(allowed)}')
    # Also disallow non-finite measurements on reloading external JSON.
    json.dumps(runs, allow_nan=False)


def summarize(runs):
    validate_runs(runs, complete=True)
    lookup = {(r['seed'], r['case']): r for r in runs}
    means = {}
    for case in CASES:
        rows = [lookup[seed, case]['metrics'] for seed in SEEDS]
        means[case] = {key: float(np.mean([row[key] for row in rows])) for key in rows[0]
                       if not isinstance(rows[0][key], dict) and
                       all(row[key] is not None for row in rows)}
        for split in ('train', 'new'):
            key = split+'_errors'
            means[case][key] = {
                'within_variance': float(np.mean([row[key]['within_variance'] for row in rows])),
                'mse': np.mean([row[key]['mse'] for row in rows], axis=0).tolist(),
                'normalized_mse': [float(np.mean([row[key]['normalized_mse'][h] for row in rows]))
                                   if all(row[key]['normalized_mse'][h] is not None for row in rows)
                                   else None for h in range(HORIZON)]}
        means[case]['training_seconds'] = float(np.mean([lookup[s, case]['training_seconds']
                                                         for s in SEEDS]))
    idx = np.random.default_rng(20261215).integers(len(SEEDS), size=(10000, len(SEEDS)))
    effects = {}
    for case in ('rollout', 'terminal'):
        delta = 100*np.array([lookup[s, case]['metrics']['transfer'] -
                             lookup[s, 'teacher']['metrics']['transfer'] for s in SEEDS])
        lo, hi = np.quantile(delta[idx].mean(1), (0.025, 0.975))
        effects[case+'_minus_teacher'] = dict(pp=float(delta.mean()), ci95_pp=[float(lo), float(hi)])
    primary = effects['rollout_minus_teacher']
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
        train, new, init = base.problem(seed)
        words = schedule(seed, STEPS, HORIZON)
        for case in CASES:
            if (seed, case) in done:
                continue
            started = perf_counter()
            params = fit(train, init, base.TRANS, words, case)
            elapsed = perf_counter()-started
            metrics = evaluate(train, new, params)
            row = dict(seed=seed, case=case, metrics=metrics, training_seconds=elapsed)
            data['runs'].append(row)
            atomic_json(partial, data)
            print(f'{len(data["runs"]):3}/192 seed={seed} case={case} saved ({elapsed:.2f}s)',
                  flush=True)
    validate_runs(data['runs'], complete=True)
    data['summary'] = summarize(data['runs'])
    return data


def verify():
    # Finite differences, independent scalar metrics and resume safeguards;
    # this suite never starts a training run.
    import unittest
    suite = unittest.defaultTestLoader.loadTestsFromName('test_multistep')
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise AssertionError('round 004 verification failed')


def check_archive(path):
    data = json.loads(path.read_text(encoding='utf-8'))
    if data['provenance'] != provenance():
        raise ValueError('archived provenance differs from current code/environment')
    np.testing.assert_equal(summarize(data['runs']), data['summary'])
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--save', action='store_true', help='train missing cases; verify existing archive')
    mode.add_argument('--check', action='store_true', help='recompute summary only; no training')
    mode.add_argument('--check-only', action='store_true', help='verify changed code; no training')
    parser.add_argument('--partial', type=Path, default=PARTIAL)
    parser.add_argument('--archive', type=Path, default=ARCHIVE)
    args = parser.parse_args()
    if args.check or (args.save and args.archive.exists()):
        data = check_archive(args.archive)
        print('Archived summary reproduced without training.')
        print(json.dumps(data['summary'], indent=2))
        return
    verify()
    if args.check_only:
        return
    data = run(args.partial)
    atomic_json(args.archive, data)
    print(json.dumps(data['summary'], indent=2), flush=True)


if __name__ == '__main__':
    main()
