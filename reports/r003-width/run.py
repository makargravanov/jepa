"""Paired hidden-width sweep with fixed inputs and nested initial weights."""

import argparse
import ctypes
import json
import os
from pathlib import Path
import platform

for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS',
            'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np

from lab import model
from lab.formula import BASELINES, canonical
from lab.loss import loss_grad
from lab.metrics import metrics


SEEDS = range(31000, 31064)
WIDTHS = (8, 24, 64, 192)
FORMULAS = {'within': canonical([dict(a='within', b='unit', weight=1)]),
            'episode': BASELINES['episode']}
FIELDS = ('same', 'unseen', 'transfer')
OUTPUT = Path(__file__).with_name('scores.json')


def check_threads():
    # Query NumPy's bundled OpenBLAS if available. Other backends use the
    # environment limits above, set before importing NumPy in a new process.
    folder = Path(np.__file__).resolve().parents[1] / 'numpy.libs'
    for file in folder.glob('*openblas*'):
        blas = ctypes.CDLL(str(file))
        for symbol in ('scipy_openblas_get_num_threads64_', 'scipy_openblas_get_num_threads',
                       'openblas_get_num_threads64_', 'openblas_get_num_threads'):
            if hasattr(blas, symbol):
                np.testing.assert_equal(getattr(blas, symbol)(), 1)
                return 'OpenBLAS, 1 thread verified'
    return '1 thread requested via environment'


def problem(seed):
    # Match the draw order of lab.model.fit at h=24 even for wider runs.
    rng = np.random.default_rng(seed)
    pos = rng.standard_normal((6, 16))
    bg = rng.standard_normal((4, 1, 16))
    train = pos + bg + 0.08 * rng.standard_normal((4, 6, 16))
    u = rng.standard_normal((16, 24))
    v = rng.standard_normal((24, 4))
    w = rng.standard_normal((6, 4, 4)) / np.sqrt(4)
    new_bg = rng.standard_normal((6, 1, 16))
    texture = 0.08 * rng.standard_normal((6, 6, 16))
    data = train, pos + new_bg + texture, pos + 2 * new_bg + texture
    extra = np.random.default_rng([seed, 3])
    n = max(WIDTHS) - 24
    u = np.hstack([u, extra.standard_normal((16, n))])
    v = np.vstack([v, extra.standard_normal((n, 4))])
    starts = {}
    for h in WIDTHS:
        starts[h] = (u[:, :h] / np.sqrt(16), np.zeros(h), v[:h] / np.sqrt(h), np.zeros(4), w)
        np.testing.assert_equal(sum(p.size for p in starts[h]), 21 * h + 100)
    for x in (*data, *(p for params in starts.values() for p in params)):
        x.flags.writeable = False
    return data, starts


def train_model(data, start, formula):
    # fit fixes its width internally. Use its encoder, backward pass and loss
    # with the same Adam update, then verify against fit at the shared width.
    params = [p.copy() for p in start]
    encoder, w = params[:-1], params[-1]
    first = [np.zeros_like(p) for p in params]
    second = [np.zeros_like(p) for p in params]
    for t in range(1, 201):
        z, hidden = model._encode(data[0], *encoder)
        loss, dz, dw = loss_grad(z, w, formula)
        if not np.isfinite(loss):
            raise FloatingPointError(f'non-finite loss at step {t}')
        grads = (*model._backward(data[0], hidden, encoder[2], dz), dw)
        for p, g, m, s in zip(params, grads, first, second, strict=True):
            m *= 0.9
            m += 0.1 * g
            s *= 0.999
            s += 0.001 * g**2
            p -= 0.01 * (m / (1 - 0.9**t)) / (np.sqrt(s / (1 - 0.999**t)) + 1e-8)
    return (*[model._encode(x, *encoder)[0] for x in data], w)


def run(check):
    rows = []
    for seed in SEEDS:
        data, starts = problem(seed)
        for h in WIDTHS:
            for name, formula in FORMULAS.items():
                trained = train_model(data, starts[h], formula)
                if check and h == 24:
                    np.testing.assert_equal(trained, model.fit(seed, formula)[:4])
                scores = metrics(*trained)
                np.testing.assert_allclose(scores['null'], 1 / 6, atol=1e-12, rtol=0)
                rows.append([seed, h, name, *(scores[k] for k in FIELDS)])
    return rows


def summarize(rows):
    order = [[seed, h, name] for seed in SEEDS for h in WIDTHS for name in FORMULAS]
    np.testing.assert_equal([r[:3] for r in rows], order)
    vals = np.array([r[3:] for r in rows]).reshape(len(SEEDS), len(WIDTHS), 2, len(FIELDS))
    idx = np.random.default_rng(20261215).integers(len(SEEDS), size=(10000, len(SEEDS)))

    def paired(diff):
        lo, hi = np.quantile(100 * diff[idx].mean(axis=1), [0.025, 0.975])
        return dict(pp=float(100 * diff.mean()), ci95_pp=[float(lo), float(hi)])

    summary = {}
    for j, field in enumerate(FIELDS):
        x = vals[:, :, :, j]
        d = x[:, :, 1] - x[:, :, 0]
        levels = {str(h): dict(params=21*h + 100, within=float(x[:, i, 0].mean()),
                               episode=float(x[:, i, 1].mean()), effect=paired(d[:, i]))
                  for i, h in enumerate(WIDTHS)}
        growth = {name: paired(x[:, -1, i] - x[:, 0, i]) for i, name in enumerate(FORMULAS)}
        summary[field] = dict(levels=levels, growth=growth, interaction=paired(d[:, -1] - d[:, 0]))
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true', help='verify archive and pilot equivalence')
    args = parser.parse_args()
    versions = dict(python=platform.python_version(), numpy=np.__version__, blas=check_threads())
    print(versions, flush=True)
    rows = run(args.check)
    summary = summarize(rows)
    for key, results in summary.items():
        print(key, results)
    if args.check:
        saved = json.loads(OUTPUT.read_text(encoding='utf-8'))
        np.testing.assert_equal(rows, saved['rows'])
        np.testing.assert_equal(summary, saved['summary'])
        print('All 512 runs, 128 pilot references and summary match.')
    else:
        doc = dict(versions=versions, columns=['seed', 'width', 'loss', *FIELDS], summary=summary,
                   rows=rows)
        OUTPUT.write_text(json.dumps(doc, allow_nan=False) + chr(10), encoding='utf-8')


if __name__ == '__main__':
    main()
