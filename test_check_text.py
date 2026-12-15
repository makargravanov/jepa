import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from tools.check_text import MAX_BYTES, check


class TextCheckTests(unittest.TestCase):
    def setUp(self):
        # A pre-commit hook may set GIT_INDEX_FILE and other repository paths.
        env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
        env.update(GIT_CONFIG_NOSYSTEM='1', GIT_CONFIG_GLOBAL=os.devnull)
        isolated = patch.dict(os.environ, env, clear=True)
        isolated.start()
        self.addCleanup(isolated.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name)
        self.git('init', '-q')

    def git(self, *args, data=None):
        return subprocess.check_output(['git', *args], cwd=self.repo, input=data).decode().strip()

    def stage(self, name, data, mode='100644'):
        oid = self.git('hash-object', '-w', '--stdin', data=data)
        self.git('update-index', '--add', '--cacheinfo', mode, oid, name)

    def commit(self):
        tree = self.git('write-tree')
        oid = self.git('-c', 'user.name=Test', '-c', 'user.email=test@example.invalid',
                       'commit-tree', tree, '-m', 'fixture')
        self.git('update-ref', 'HEAD', oid)
        return oid

    def test_separate_index_commit_and_worktree(self):
        name = 'папка/a b.py'
        self.stage(name, 'привет\tмир\r\n'.encode(), mode='100755')
        self.commit()
        self.stage(name, b'bad\0blob')
        (self.repo / name).parent.mkdir()
        (self.repo / name).write_bytes(b'clean')
        self.assertEqual(check('HEAD', self.repo), [])
        self.assertEqual(len(check(repo=self.repo)), 1)
        self.commit()
        self.stage(name, b'clean')
        self.assertEqual(len(check('HEAD', self.repo)), 1)
        self.assertEqual(check(repo=self.repo), [])

    def test_content_and_size(self):
        self.stage('limit.md', b'a' * MAX_BYTES)
        self.stage('empty.py', b'')
        self.assertEqual(check(repo=self.repo), [])
        invalid = [b'\x80', b'\x1b', b'\x7f', b'\xc2\x9d', b'x' * (MAX_BYTES + 1),
                   b'version https://git-lfs.github.com/spec/v1\n', b'sk-' + b'a' * 30]
        for number, data in enumerate(invalid):
            self.stage(f'bad{number}.txt', data)
        self.assertEqual(len(check(repo=self.repo)), len(invalid))

    def test_paths_even_with_identical_text(self):
        self.stage('allowed.txt', b'ok')
        blocked = ['image.PNG', 'dist/text', '.lake/info', 'weights/best', 'model.pt',
                   'datasets/set.json', 'file.parquet', '.env.local', 'credentials.json',
                   'config/API_KEY.txt', 'id_ed25519', 'x.pEm', 'lean-4.37.0-windows/README']
        for name in blocked:
            self.stage(name, b'ok')
        self.assertEqual(len(check(repo=self.repo)), len(blocked))

    def test_non_regular_modes(self):
        commit = self.commit()
        self.stage('link', b'target.txt', mode='120000')
        self.git('update-index', '--add', '--cacheinfo', '160000', commit, 'submodule')
        self.commit()
        for ref in (None, 'HEAD'):
            self.assertEqual(len(check(ref, self.repo)), 2)


if __name__ == '__main__':
    unittest.main()
