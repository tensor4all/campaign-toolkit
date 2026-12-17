"""site.py: GitHub blob links are repository-root relative; remotes normalise to https."""
import io
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import yaml

TOOLKIT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TOOLKIT))

from campaign_toolkit import hostinfo, record_run, site  # noqa: E402


def _repo(tmp, remote):
    root = pathlib.Path(tmp) / 'repo'
    sub = root / 'result' / 'zen5-cpu' / 'k' / 'throughput'
    sub.mkdir(parents=True)
    subprocess.run(['git', 'init', '-q', str(root)], check=True)
    subprocess.run(['git', '-C', str(root), 'remote', 'add', 'origin', remote], check=True)
    (sub / 'throughput-cholesky-v2.svg').write_text('<svg/>')
    (sub / 'throughput-cholesky-v2.md').write_text('| a |\n')
    page = root / 'result' / 'zen5-cpu' / 'k' / 'abc123456789-x.md'
    page.write_text('# page\n')
    return root


class BlobBase(unittest.TestCase):
    def test_remote_forms(self):
        want = 'https://github.com/org/repo'
        for remote in ('git@github.com:org/repo.git', 'git@github.com:org/repo',
                       'ssh://git@github.com/org/repo.git', 'https://github.com/org/repo.git',
                       'https://github.com/org/repo'):
            with tempfile.TemporaryDirectory() as tmp:
                root = _repo(tmp, remote)
                self.assertEqual(site._blob_base(root), want, remote)


class RepoRootLinks(unittest.TestCase):
    def test_links_relative_to_repo_root(self):
        for remote in ('git@github.com:org/repo.git', 'https://github.com/org/repo.git'):
            with tempfile.TemporaryDirectory() as tmp:
                root = _repo(tmp, remote)
                out = site.write_site(root / 'result').read_text()
                base = 'https://github.com/org/repo/blob/main/result/zen5-cpu/k'
                self.assertIn(f'href="{base}/throughput/throughput-cholesky-v2.md"', out)
                self.assertIn(f'href="{base}/abc123456789-x.md"', out)
                self.assertNotIn('github.com:', out)
                self.assertNotIn('blob/main/zen5-cpu', out)


NEW, OLD = 'bbbbbbbbbbbb', 'aaaaaaaaaaaa'


def _stamped(path, stamp):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'# page\n\n- timestamp: `{stamp}`\n')
    return path


def _campaign(tmp, pin):
    root = pathlib.Path(tmp) / 'camp'
    root.mkdir()
    subprocess.run(['git', 'init', '-q', str(root)], check=True)
    subprocess.run(['git', '-C', str(root), 'remote', 'add', 'origin',
                    'git@github.com:org/camp.git'], check=True)
    (root / 'pins').mkdir()
    (root / 'pins' / 'lib.rev').write_text(f'# comment\n{pin}0000000000000000000000000000\n')
    return root, root / 'result' / 'zen5-cpu' / 'kern'


def _site(root):
    return site.write_site(root / 'result', pins=['pins/lib.rev']).read_text()


class LatestGeneration(unittest.TestCase):
    def test_two_pins_only_the_pinned_page_is_linked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, suite = _campaign(tmp, NEW)
            _stamped(suite / f'{OLD}-mkl-timing-v2.md', '2026-10-01T00:00:00Z')
            _stamped(suite / f'{NEW}-mkl-timing-v2.md', '2026-10-20T00:00:00Z')
            out = _site(root)
            self.assertIn(f'{NEW}-mkl-timing-v2.md"', out)
            self.assertNotIn(OLD, out)
            self.assertNotIn('not at the pinned revision', out)
            self.assertNotIn('superseded', out)

    def test_two_vendor_arms_at_the_pin_are_both_linked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, suite = _campaign(tmp, NEW)
            for arm in ('mkl', 'openblas'):
                _stamped(suite / f'{OLD}-{arm}-timing-v2.md', '2026-10-01T00:00:00Z')
                _stamped(suite / f'{NEW}-{arm}-timing-v2.md', '2026-10-20T00:00:00Z')
            out = _site(root)
            self.assertIn(f'{NEW}-mkl-timing-v2.md"', out)
            self.assertIn(f'{NEW}-openblas-timing-v2.md"', out)
            self.assertNotIn(OLD, out)

    def test_no_page_at_the_pin_is_named_not_linked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, suite = _campaign(tmp, NEW)
            _stamped(suite / f'{NEW}-mkl-timing-v2.md', '2026-10-20T00:00:00Z')
            other = root / 'result' / 'zen5-cpu' / 'other'
            _stamped(other / f'{OLD}-mkl-timing-v2.md', '2026-10-01T00:00:00Z')
            _stamped(other / 'cccccccccccc-openblas-timing-v2.md', '2026-10-05T00:00:00Z')
            out = _site(root)
            self.assertIn(f'kern/{NEW}-mkl-timing-v2.md"', out)
            self.assertNotIn('other/', out.replace('Not recorded at the current pin: other (mkl, openblas)', ''))
            self.assertNotIn(OLD, out)
            self.assertNotIn('cccccccccccc', out)
            self.assertIn('Not recorded at the current pin: other (mkl, openblas)', out)


def _commit(root, message, when):
    env = {'GIT_AUTHOR_NAME': 't', 'GIT_AUTHOR_EMAIL': 't@x', 'GIT_COMMITTER_NAME': 't',
           'GIT_COMMITTER_EMAIL': 't@x', 'GIT_AUTHOR_DATE': when, 'GIT_COMMITTER_DATE': when,
           'PATH': '/usr/bin:/bin'}
    subprocess.run(['git', '-C', str(root), 'add', '-A'], check=True)
    subprocess.run(['git', '-C', str(root), '-c', 'commit.gpgsign=false', 'commit', '-q', '-m', message],
                   check=True, env=env)
    return subprocess.run(['git', '-C', str(root), 'rev-parse', 'HEAD'], capture_output=True,
                          text=True, check=True).stdout.strip()


class History(unittest.TestCase):
    def test_history_page_and_single_landing_link(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, suite = _campaign(tmp, NEW)
            _stamped(suite / f'{OLD}-mkl-timing-v2.md', '2026-10-01T00:00:00Z')
            _stamped(suite / f'{OLD}-openblas-timing-v2.md', '2026-10-01T00:00:00Z')
            sha1 = _commit(root, 'first record', '2026-10-01T12:34:00+00:00')
            (root / 'README.txt').write_text('unrelated')
            _commit(root, 'unrelated', '2026-10-05T00:00:00+00:00')
            (suite / f'{OLD}-openblas-timing-v2.md').unlink()
            _stamped(suite / f'{NEW}-mkl-timing-v2.md', '2026-10-20T00:00:00Z')
            sha2 = _commit(root, 'second record', '2026-10-20T08:00:00+00:00')
            out = _site(root)
            hist = (root / 'result' / 'history.html').read_text()
            self.assertEqual(out.count('history.html'), 1)
            self.assertIn('History of published records', out)
            self.assertNotIn(OLD, out)
            self.assertEqual(hist.count('<h2>'), 2)
            self.assertLess(hist.index(sha2[:10]), hist.index(sha1[:10]))
            self.assertIn('2026-10-01 12:34 UTC', hist)
            self.assertIn('first record', hist)
            self.assertNotIn('unrelated', hist)
            self.assertIn(f'<code>{NEW}</code>', hist)  # pin read at the commit
            base = 'https://github.com/org/camp'
            rel = 'result/zen5-cpu/kern'
            gone = f'{OLD}-openblas-timing-v2.md'
            self.assertIn(f'{base}/blob/{sha1}/{rel}/{gone}', hist)
            self.assertNotIn(f'{base}/blob/{sha2}/{rel}/{gone}', hist)
            self.assertEqual(hist.count(f'/{gone}"'), 1)
            self.assertIn(f'{base}/blob/{sha2}/{rel}/{NEW}-mkl-timing-v2.md', hist)
            self.assertIn(f'{base}/blob/{sha2}/{rel}/{OLD}-mkl-timing-v2.md', hist)  # carried over
            self.assertIn('<details>', hist)
            self.assertIn(f'{base}/commit/{sha2}', hist)


class GeneratedFilesAreNotRecords(unittest.TestCase):
    def test_an_index_or_history_commit_is_not_a_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, suite = _campaign(tmp, NEW)
            _stamped(suite / f'{NEW}-mkl-timing-v2.md', '2026-10-20T00:00:00Z')
            _commit(root, 'record', '2026-10-20T08:00:00+00:00')
            (root / 'result' / 'INDEX.md').write_text('# index\n')
            (root / 'result' / 'HISTORY.md').write_text('# history\n')
            _commit(root, 'regenerate the index and history', '2026-10-21T08:00:00+00:00')
            entries = site.history_pages(root, 'result')
            self.assertEqual([e['subject'] for e in entries], ['record'])
            _site(root)
            self.assertNotIn('HISTORY', (root / 'result' / 'index.html').read_text())


class IntelPowerSummary(unittest.TestCase):
    def _intel_power(self, root, no_turbo, governor=None):
        p = root / 'sys/devices/system/cpu/intel_pstate/no_turbo'
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f'{no_turbo}\n')
        if governor is not None:
            g = root / 'sys/devices/system/cpu/cpu0/cpufreq/scaling_governor'
            g.parent.mkdir(parents=True, exist_ok=True)
            g.write_text(f'{governor}\n')
        return hostinfo.power_state(root)

    def _row(self, run_dir, power):
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / 'run.yaml').write_text(yaml.safe_dump({'host': {'power': power}}, sort_keys=False))
        return {'version': '0.1.0', 'commit': 'aaaaaaaaaaaa', 'date': '2026-12-17', 'run_dir': run_dir}

    def test_intel_only_turbo_on_and_off_in_profile_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = pathlib.Path(tmp)
            # Intel-only host with turbo ON, recorded via the FBENCH_ALLOW_BOOST=1 deviation path.
            on_power = self._intel_power(base / 'sys-on', no_turbo='0', governor='performance')
            self.assertEqual(on_power, {'intel_no_turbo': '0', 'governor': 'performance', 'boost_disabled': False})
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop('FBENCH_ALLOW_BOOST', None)
                with self.assertRaisesRegex(SystemExit, r'intel_no_turbo=0'):
                    record_run.require_boost_disabled(on_power)
            with mock.patch.dict(os.environ, {'FBENCH_ALLOW_BOOST': '1'}), \
                 mock.patch('sys.stderr', new_callable=io.StringIO) as err:
                record_run.require_boost_disabled(on_power)
                self.assertIn('intel_no_turbo=0', err.getvalue())
            on_row = self._row(base / 'run-on', on_power)
            self.assertEqual(
                site.profile_summary([on_row], dual=False),
                'pin: 0.1.0 <code>aaaaaaaaaaaa</code> &middot; measured: 2026-12-17 &middot; '
                'power: turbo on, governor performance &middot; toolchain: not recorded',
            )

            # Intel-only host with turbo OFF.
            off_power = self._intel_power(base / 'sys-off', no_turbo='1', governor='performance')
            self.assertEqual(off_power, {'intel_no_turbo': '1', 'governor': 'performance', 'boost_disabled': True})
            record_run.require_boost_disabled(off_power)
            off_row = self._row(base / 'run-off', off_power)
            self.assertEqual(
                site.profile_summary([off_row], dual=False),
                'pin: 0.1.0 <code>aaaaaaaaaaaa</code> &middot; measured: 2026-12-17 &middot; '
                'power: turbo off, governor performance &middot; toolchain: not recorded',
            )

            # Intel-only host without a governor still renders turbo evidence, never `not recorded`.
            bare_power = self._intel_power(base / 'sys-bare', no_turbo='0')
            bare_row = self._row(base / 'run-bare', bare_power)
            self.assertEqual(
                site.profile_summary([bare_row], dual=False),
                'pin: 0.1.0 <code>aaaaaaaaaaaa</code> &middot; measured: 2026-12-17 &middot; '
                'power: turbo on &middot; toolchain: not recorded',
            )


if __name__ == '__main__':
    unittest.main()
