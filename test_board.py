import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.board import read_tasks


ROOT = Path(__file__).resolve().parent
BOARD = ROOT / 'tools' / 'board.py'
TASKS = ROOT / 'coordination' / 'tasks.json'


class BoardTests(unittest.TestCase):
    def test_catalogue(self):
        tasks = read_tasks(TASKS.read_text(encoding='utf-8'))
        self.assertTrue(tasks)
        with self.assertRaises(ValueError):
            read_tasks('[{"id":"../escape","title":"x","question":"x","acceptance":"x"}]')

    def test_two_clones_and_a_stale_claim(self):
        env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
        env.update(GIT_CONFIG_NOSYSTEM='1', GIT_CONFIG_GLOBAL=os.devnull,
                   GIT_AUTHOR_NAME='Worker', GIT_COMMITTER_NAME='Worker',
                   GIT_AUTHOR_EMAIL='test@example.invalid', GIT_COMMITTER_EMAIL='test@example.invalid',
                   PYTHONUTF8='1', PYTHONPATH=str(ROOT))

        def run(cwd, *args, ok=True):
            p = subprocess.run(args, cwd=cwd, env=env, capture_output=True, encoding='utf-8')
            self.assertEqual(p.returncode == 0, ok, p.stderr)
            return p.stdout.strip()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run(root, 'git', 'init', '-b', 'main', '--bare', 'origin.git')
            run(root, 'git', 'clone', 'origin.git', 'a')
            a, b = root / 'a', root / 'b'
            (a / 'coordination').mkdir()
            (a / 'coordination/tasks.json').write_bytes(TASKS.read_bytes())
            run(a, 'git', 'add', 'coordination/tasks.json')
            run(a, 'git', 'commit', '-m', 'initial')
            run(a, 'git', 'push', 'origin', 'main')
            run(root, 'git', 'clone', 'origin.git', 'b')
            task = next(iter(read_tasks(TASKS.read_text(encoding='utf-8'))))
            base = run(b, 'git', 'rev-parse', 'HEAD')
            self.assertIn('open', run(b, sys.executable, BOARD, 'show', task))
            run(a, sys.executable, BOARD, 'claim', task, '--as', 'worker')
            # Simulate B seeing open just before A pushed. Exercise the actual
            # server-side guard instead of relying on a refreshed board.
            run(b, sys.executable, '-c',
                f'from tools.board import claim; claim("{base}", "{task}", "worker")', ok=False)
            self.assertFalse((b / '.worktrees' / task).exists())
            self.assertIn('claimed worker', run(b, sys.executable, BOARD, 'show', task))
            work = a / '.worktrees' / task
            report = work / 'reports' / task / 'REPORT.md'
            report.parent.mkdir(parents=True)
            report.write_text('replayed', encoding='utf-8')
            run(work, 'git', 'add', 'reports')
            run(work, 'git', 'commit', '-m', 'Report')
            run(work, 'git', 'push')
            self.assertIn('review worker', run(b, sys.executable, BOARD, 'show', task))
            self.assertEqual(run(a, 'git', 'rev-parse', 'HEAD'), base)
            run(a, 'git', 'merge', '--ff-only', f'work/{task}')
            run(a, 'git', 'push', 'origin', 'main')
            self.assertIn('merged', run(b, sys.executable, BOARD, 'show', task))


if __name__ == '__main__':
    unittest.main()
