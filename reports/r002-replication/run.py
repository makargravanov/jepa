"""Fresh paired replication of covariance ablation and alternating backgrounds."""

import argparse
from importlib import import_module
import json
from pathlib import Path
import platform

import numpy as np

from lab.model import fit
from lab.pilot import compare, evaluate


count = import_module('reports.r002-background-count.run')
cov = import_module('reports.r002-covariance.run')
SEEDS = range(2700, 2828)
OUTPUT = Path(__file__).with_name('scores.json')


def run():
    np.testing.assert_equal(count.STEPS, 200)
    np.testing.assert_equal(count.BASELINES['episode'], cov.FULL)
    np.testing.assert_equal(cov.FULL, (('cov', 'unit', 0.1), *cov.WITHIN))
    for seed in SEEDS:
        initial = fit(seed, cov.FULL, steps=0)
        reduced = fit(seed, cov.WITHIN, steps=0)
        np.testing.assert_equal(initial, reduced)

    ablated = evaluate({'within': cov.WITHIN}, SEEDS)['within']['runs']
    rows = []
    for seed, baseline in zip(SEEDS, ablated, strict=True):
        np.testing.assert_equal(seed, baseline['seed'])
        pair = count.evaluate(seed)
        pair['ablated'] = dict(within=baseline['unseen'], between=baseline['transfer'])
        rows.append(pair)
    return rows


def summarize(rows):
    np.testing.assert_equal([r['seed'] for r in rows], list(SEEDS))
    full = [dict(seed=r['seed'], transfer=r['four']['between']) for r in rows]
    reduced = [dict(seed=r['seed'], transfer=r['ablated']['between']) for r in rows]
    return dict(
        between_episode_minus_within=dict(
            episode=float(np.mean([r['transfer'] for r in full])),
            within=float(np.mean([r['transfer'] for r in reduced])),
            **compare(full, reduced)),
        unseen_eight_minus_four=count.summarize(rows)['within'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true', help='reproduce archived results without writing')
    args = parser.parse_args()
    rows = run()
    summary = summarize(rows)
    versions = dict(python=platform.python_version(), numpy=np.__version__)
    print(versions)
    print(json.dumps(summary, indent=2))
    if args.check:
        saved = json.loads(OUTPUT.read_text(encoding='utf-8'))
        np.testing.assert_equal(rows, saved['runs'])
        np.testing.assert_equal(summary, saved['summary'])
        print('All 128 triples and both summaries match.')
    else:
        doc = dict(versions=versions, summary=summary, runs=rows)
        OUTPUT.write_text(json.dumps(doc, indent=2, allow_nan=False) + chr(10), encoding='utf-8')


if __name__ == '__main__':
    main()
