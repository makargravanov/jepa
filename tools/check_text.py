"""Validate the full Git index or a committed tree before publication."""

import argparse
from pathlib import PurePosixPath
import re
import subprocess
import sys


MAX_BYTES = 1 << 20
BLOCKED_DIRS = set('''
    build dist target bin obj out .lake .venv venv node_modules __pycache__ .cache
    .pytest_cache .mypy_cache .ruff_cache .tox results artifacts runs wandb
    weights checkpoints datasets dataset data .ssh .aws .codex .codex-local
'''.split())
BLOCKED_SUFFIXES = set('''
    exe dll so dylib pyd pyc pyo pdb lib a o obj class jar war wasm whl egg
    olean ilean trace msi dmg iso zip tar gz bz2 xz 7z rar zst tgz cab
    png jpg jpeg gif ico bmp tiff webp avif pdf psd doc docx xls xlsx ppt pptx
    mp3 mp4 avi mov mkv wav flac webm ttf otf woff woff2 db sqlite sqlite3
    bin pt pth ckpt safetensors gguf onnx pkl pickle npy npz h5 hdf5 keras joblib
    parquet arrow feather tfrecord csv tsv jsonl ndjson pem key p12 pfx jks der
'''.split())
PRIVATE_NAME = re.compile(
    r'(^|[._-])(secrets?|credentials?|access[_-]?tokens?|tokens?|passwords?|api[_-]?keys?|'
    r'private[_-]?keys?|id_rsa|id_ed25519|id_ecdsa|auth|netrc|npmrc|pypirc|env)([._-]|$)'
)
CONTROLS = re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]')


def forbidden(path):
    parts = PurePosixPath(path.casefold()).parts
    return (any(p in BLOCKED_DIRS or p.startswith('lean-4.') for p in parts[:-1])
            or any(PRIVATE_NAME.search(p) for p in parts)
            or parts[-1].split('.')[-1] in BLOCKED_SUFFIXES
            or parts[-1].split('.')[0] in {'weights', 'dataset', 'checkpoint'})


def check(ref=None, repo='.'):
    def git(*args):
        return subprocess.check_output(['git', '--no-replace-objects', *args], cwd=repo)

    if ref is None:
        records = git('ls-files', '-z', '--stage', '--full-name')
    else:
        commit = git('rev-parse', '--verify', '--end-of-options', ref + '^{commit}').strip()
        records = git('ls-tree', '-rz', '--full-tree', commit.decode('ascii'))

    errors = []
    checked = {}
    for entry in records.split(b'\0'):
        if not entry:
            continue
        meta, raw_path = entry.split(b'\t', 1)
        mode, second, third = meta.decode('ascii').split()
        oid = second if ref is None else third
        try:
            path = raw_path.decode('utf-8')
        except UnicodeDecodeError:
            errors.append(f'{raw_path!r}: invalid UTF-8 filename')
            continue
        if mode not in ('100644', '100755'):
            problem = 'only regular files allowed'
        elif ref is None and third != '0':
            problem = 'unresolved merge'
        elif forbidden(path) or not path.isprintable():
            problem = 'forbidden filename'
        else:
            if oid not in checked:
                # Check object size before loading any potentially large data.
                if int(git('cat-file', '-s', oid)) > MAX_BYTES:
                    checked[oid] = 'larger than 1 MiB'
                else:
                    checked[oid] = content_error(git('cat-file', 'blob', oid))
            problem = checked[oid]
        if problem:
            errors.append(f'{ascii(path)}: {problem}')
    return errors


def content_error(data):
    try:
        text = data.decode('utf-8')
    except UnicodeDecodeError:
        return 'invalid UTF-8'
    if re.search(r'\bsk-[A-Za-z0-9_-]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----', text):
        return 'possible credential'
    if CONTROLS.search(text):
        return 'control character'
    if text.startswith('version https://git-lfs.github.com/spec/v1'):
        return 'Git LFS pointer'
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ref', help='check a commit such as HEAD instead of the index')
    args = parser.parse_args()
    try:
        errors = check(args.ref)
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f'Git check failed: {exc}', file=sys.stderr)
        return 2
    if errors:
        print(*errors, sep='\n', file=sys.stderr)
        return 1
    print('Text checks passed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
