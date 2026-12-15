"""Git-backed experiment queue. Only 'claim' writes to a remote."""

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
from uuid import uuid4


MAIN = 'refs/remotes/origin/main'
TASKS = 'coordination/tasks.json'


def git(*args):
    return subprocess.check_output(['git', *args]).decode('utf-8').strip()


def read_tasks(text):
    tasks = {}
    for row in json.loads(text):
        if not isinstance(row, dict) or set(row) != {'id', 'title', 'question', 'acceptance'}:
            raise ValueError('invalid task fields')
        if not all(isinstance(v, str) and v.isprintable() and v.strip() for v in row.values()):
            raise ValueError('expected nonempty single-line fields')
        name = row['id']
        if not re.fullmatch(r'r[0-9]{3}-[a-z0-9]+(-[a-z0-9]+)*', name) or name in tasks:
            raise ValueError(f'bad or duplicate task id {name!r}')
        tasks[name] = row
    return tasks


def snapshot():
    git('fetch', '--quiet', '--no-tags', '--prune', 'origin',
        f'+refs/heads/main:{MAIN}', '+refs/heads/work/*:refs/remotes/origin/work/*')
    base = git('rev-parse', MAIN)
    tasks = read_tasks(git('show', f'{base}:{TASKS}'))
    branches = dict(line.split() for line in git('for-each-ref', '--format=%(refname) %(objectname)',
                                                 'refs/remotes/origin/work/').splitlines())
    return base, tasks, branches


def status(base, branches, name):
    report = f'reports/{name}/REPORT.md'
    if git('ls-tree', '--name-only', base, '--', report):
        return 'merged', ''
    ref = branches.get(f'refs/remotes/origin/work/{name}')
    if ref is None:
        return 'open', ''
    subject = git('log', '-1', '--format=%s', '--fixed-strings', f'--grep=Claim {name} by ', ref)
    owner = subject.removeprefix(f'Claim {name} by ')
    if not re.fullmatch('[a-zA-Z0-9_-]{1,40}', owner):
        owner = '?'
    state = 'review' if git('ls-tree', '--name-only', ref, '--', report) else 'claimed'
    return state, owner


def claim(base, name, owner):
    if not re.fullmatch('[a-zA-Z0-9_-]{1,40}', owner):
        raise ValueError('use a short public alias containing letters, digits, _ or -')
    branch = f'work/{name}'
    target = f'refs/heads/{branch}'
    path = Path('.worktrees') / name
    if path.exists() or git('branch', '--list', branch):
        raise ValueError(f'local worktree or branch already exists for {name}')
    # The unique empty commit prevents even two identical workers in the same
    # second from treating an "up-to-date" push as a successful acquisition.
    commit = git('commit-tree', f'{base}^{{tree}}', '-p', base,
                 '-m', f'Claim {name} by {owner}', '-m', uuid4().hex)
    # Empty expected object ID means the branch MUST NOT already exist.
    git('push', '--quiet', f'--force-with-lease={target}:', 'origin', f'{commit}:{target}')
    print(f'Claimed {name} at {commit}. Base {base}.', flush=True)
    try:
        git('worktree', 'add', '-q', '-b', branch, str(path), commit)
        git('-C', str(path), 'branch', '--set-upstream-to', f'origin/{branch}')
    except subprocess.CalledProcessError:
        print(f'Claim is remote. Fetch origin and resume {branch} in a clean clone.', file=sys.stderr)
        raise
    print(f'Work in {path.resolve()}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='action', required=True)
    sub.add_parser('list')
    sub.add_parser('show').add_argument('task')
    take = sub.add_parser('claim')
    take.add_argument('task')
    take.add_argument('--as', dest='owner', required=True)
    args = p.parse_args()
    if git('rev-parse', '--show-prefix'):
        p.error('run from the repository root')
    base, tasks, branches = snapshot()
    if args.action == 'list':
        for name, task in tasks.items():
            state, owner = status(base, branches, name)
            print(f"{state:8} {owner:12} {name:28} {task['title']}")
        return
    if args.task not in tasks:
        p.error('unknown task')
    task = tasks[args.task]
    state, owner = status(base, branches, args.task)
    print(args.task, state, owner)
    print(task['question'], task['acceptance'], sep='\n')
    if args.action == 'claim':
        if state != 'open':
            p.error('task is not open')
        claim(base, args.task, args.owner)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, subprocess.CalledProcessError, OSError) as exc:
        sys.exit(f'Board failed. Refresh with list before retrying. {exc}')
