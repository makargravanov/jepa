"""Round 006: background diversity under nonlinear and pixel observations."""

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

from lab.diversity import CASES, fit
from lab.geometry import FAMILIES, MIX, MARKER, WALL_VALUE, problem
from lab.model import _encode
from lab.multistep import schedule


previous = import_module('reports.r005-background-diversity.run')
r004 = import_module('reports.r004-multistep.run')
base = previous.base
SEEDS = range(36000, 36064)
STEPS, HORIZON = 300, 4
ARCHIVE = Path(__file__).with_name('scores.json')
PARTIAL = Path('results/r006-observation-diversity/partial.json')
ROOT = Path(__file__).resolve().parents[2]
SOURCES = (*previous.SOURCES, 'lab/geometry.py',
           'reports/r006-observation-diversity/run.py')
CONTRASTS = {
    'rollout16_minus_rollout4': {'rollout16': 1, 'rollout4': -1},
    'teacher16_minus_teacher4': {'teacher16': 1, 'teacher4': -1},
    'rollout4_minus_teacher4': {'rollout4': 1, 'teacher4': -1},
    'rollout16_minus_teacher16': {'rollout16': 1, 'teacher16': -1},
    'interaction': {'rollout16': 1, 'teacher16': -1, 'rollout4': -1, 'teacher4': 1}}
CONFIG = dict(version=1, seeds=list(SEEDS), families=list(FAMILIES), cases=CASES,
              steps=STEPS, horizon=HORIZON, learning_rate=0.01, within_weight=1,
              cov_weight=0.1, data_stream=[5, 20261215], action_stream=[4, 20261215],
              shared_slot_noise=True, background_groups=4, backgrounds_per_group=4,
              bilinear_mix=MIX, pixel_marker=MARKER, pixel_wall=WALL_VALUE,
              bootstrap_seed=20261215, bootstrap_samples=10000,
              predictor_examples_per_update=832)


def provenance():
    return dict(config=json.loads(json.dumps(CONFIG)), source_format='utf8-lf',
                sources={s: sha256((ROOT/s).read_text(encoding='utf-8').encode('utf-8')).hexdigest()
                         for s in SOURCES},
                python=platform.python_version(), numpy=np.__version__,
                threads={key: os.environ[key] for key in
                         ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS')})


def evaluate(groups, new, params):
    result = base.evaluate(new, params)
    splits = (('first_group', groups[0]), ('other_groups', groups[1:].reshape(-1, base.N, 16)),
              ('new', new))
    for name, obs in splits:
        z = _encode(obs, *params[:4])[0]
        result[name] = dict(errors=r004.horizon_errors(z, base.rollouts(z, params)),
                            global_rank=previous.rank(z, within=False),
                            within_rank=previous.rank(z, within=True))
    result['first_group_success'] = base.evaluate(groups[0], params)['unseen']
    return result


def validate_runs(runs, complete):
    keys = [(r['seed'], r['family'], r['case']) for r in runs]
    allowed = {(s, f, c) for s in SEEDS for f in FAMILIES for c in CASES}
    if len(set(keys)) != len(keys) or not set(keys) <= allowed:
        raise ValueError('duplicate or unknown seed/family/case in measurements')
    if complete and set(keys) != allowed:
        raise ValueError(f'incomplete measurements: {len(keys)}/{len(allowed)}')
    json.dumps(runs, allow_nan=False)


def summarize(runs):
    validate_runs(runs, complete=True)
    lookup = {(r['seed'], r['family'], r['case']): r for r in runs}
    means = {
        family: {
            case: previous.mean_tree(
                [lookup[s, family, case]['metrics'] for s in SEEDS])
            for case in CASES}
        for family in FAMILIES}
    for family in FAMILIES:
        for case in CASES:
            means[family][case]['training_seconds'] = float(np.mean(
                [lookup[s, family, case]['training_seconds'] for s in SEEDS]))
    idx = np.random.default_rng(20261215).integers(len(SEEDS),
                                                   size=(10000, len(SEEDS)))
    effects = {}
    for family in FAMILIES:
        effects[family] = {}
        for name, coefficients in CONTRASTS.items():
            delta = 100*np.array([
                sum(w*lookup[s, family, c]['metrics']['transfer']
                    for c, w in coefficients.items())
                for s in SEEDS])
            lo, hi = np.quantile(delta[idx].mean(1), (0.025, 0.975))
            effects[family][name] = dict(
                pp=float(delta.mean()), ci95_pp=[float(lo), float(hi)],
                positive_seeds=int(np.sum(delta > 0)))
    primary = effects['pixels']['rollout16_minus_rollout4']
    gate = bool(means['pixels']['rollout4']['first_group_success'] >= 0.9 and
                means['pixels']['rollout16']['first_group_success'] >= 0.9)
    return dict(means=means, effects=effects, seeds=len(SEEDS), trainings=len(runs),
                task_pairs=len(base.TASKS), words=len(base.WORDS),
                random_success=float(base.SUCCESS.mean()),
                pixel_first_group_ok=gate,
                advance=bool(primary['pp'] >= 5 and primary['ci95_pp'][0] > 0 and gate))


def run(partial=PARTIAL):
    expected = provenance()
    if partial.exists():
        data = json.loads(partial.read_text(encoding='utf-8'))
        if data['provenance'] != expected:
            raise ValueError('resume provenance/config differs; use a separate output path')
    else:
        data = dict(provenance=expected, runs=[])
    validate_runs(data['runs'], complete=False)
    done = {(r['seed'], r['family'], r['case']) for r in data['runs']}
    for seed in SEEDS:
        missing = [(f, c) for f in FAMILIES for c in CASES
                   if (seed, f, c) not in done]
        if not missing:
            continue
        words = schedule(seed, STEPS, HORIZON)
        for family in FAMILIES:
            cases = [c for f, c in missing if f == family]
            if not cases:
                continue
            groups, new, init = problem(seed, family, base.N)
            for case in cases:
                started = perf_counter()
                params = fit(groups, init, base.TRANS, words, case)
                elapsed = perf_counter()-started
                metrics = evaluate(groups, new, params)
                data['runs'].append(dict(seed=seed, family=family, case=case,
                                         metrics=metrics, training_seconds=elapsed))
                previous.previous.atomic_json(partial, data)
                print(f'{len(data["runs"]):3}/768 seed={seed} family={family} '
                      f'case={case} saved ({elapsed:.2f}s)', flush=True)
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
    suite = unittest.defaultTestLoader.loadTestsFromNames(
        ['test_multistep', 'test_diversity', 'test_geometry'])
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise AssertionError('round 006 verification failed')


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
        previous.previous.atomic_json(args.archive, data)
    print(json.dumps(data['summary'], indent=2), flush=True)


if __name__ == '__main__':
    main()
