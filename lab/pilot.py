"""Reproduce the pre-specified first round in PLAN.md."""

import argparse
import json
from pathlib import Path
import platform
from statistics import fmean

import numpy as np

from .codex import parse
from .formula import BASELINES, describe, key
from .metrics import metrics
from .model import fit


ROUND = Path(__file__).resolve().parents[1] / 'rounds' / '001'
DEV = range(8)
TEST = range(1000, 1032)


def candidates():
    formulas = BASELINES.copy()
    for agent in ('dynamics', 'invariance'):
        raw = (ROUND / f'{agent}.json').read_text(encoding='utf-8-sig')
        for i, (formula, _) in enumerate(parse(raw, 4), 1):
            if formula in formulas.values():
                raise ValueError(f'duplicate proposal {agent}-{i}')
            formulas[f'{agent}-{i}'] = formula
    return formulas


def evaluate(formulas, seeds):
    scores = {}
    for name, formula in formulas.items():
        rows = []
        for seed in seeds:
            train, new, strong, w, mse = fit(seed, formula)
            row = metrics(train, new, strong, w)
            if abs(row['null'] - 1 / 6) > 1e-12:
                raise ArithmeticError(f'failed negative control for {name}, seed {seed}')
            rows.append(dict(seed=seed, mse=mse, **row))
        means = {}
        for field in rows[0].keys() - {'seed'}:
            values = [r[field] for r in rows if r[field] is not None]
            means[field] = fmean(values) if values else None
        scores[name] = dict(formula=describe(formula), id=key(formula), mean=means, runs=rows)
        print(f"{name:15} transfer {means['transfer']:6.2%}  strong {means['strong']:6.2%}"
              f"  {describe(formula)}", flush=True)
    return scores


def best(scores, names):
    return min(names, key=lambda name: (-scores[name]['mean']['transfer'], name))


def compare(a, b):
    if [row['seed'] for row in a] != [row['seed'] for row in b]:
        raise ValueError('mismatched seeds')
    diff = np.array([x['transfer'] - y['transfer'] for x, y in zip(a, b, strict=True)])
    rng = np.random.default_rng(20261215)
    draws = rng.choice(diff, size=(10000, len(diff))).mean(axis=1)
    low, high = np.quantile(draws, [0.025, 0.975])
    return dict(delta_pp=100 * float(diff.mean()), ci95_pp=[100 * float(low), 100 * float(high)],
                advance=bool(diff.mean() >= 0.05 and low > 0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('results/pilot.json'),
                        help='write a fresh copy outside the archived pilot')
    output = parser.parse_args().output
    if output.resolve().is_relative_to(ROUND.resolve()):
        parser.error('keep the archived pilot unchanged')
    formulas = candidates()
    print('Selection')
    dev = evaluate(formulas, DEV)
    agent = best(dev, formulas.keys() - BASELINES.keys())
    control = best(dev, BASELINES)
    print('Locked for comparison:', agent, control, flush=True)
    test = evaluate({**BASELINES, agent: formulas[agent]}, TEST)
    result = compare(test[agent]['runs'], test[control]['runs'])
    print(result)
    report = dict(python=platform.python_version(), numpy=np.__version__,
                  agent=agent, control=control, comparison=result, development=dev, test=test)
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(
        json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(f'Saved {output}')


if __name__ == '__main__':
    main()
