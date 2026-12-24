"""Recorder-only tests stub process execution; boundary integration has its own tests."""
import pathlib
import subprocess
from unittest import mock

from campaign_toolkit import frequency, record_run


def patch_rehearsal(test):
    """The rehearsal (#186) runs the recorder a second time; tests that count the calls of one
    recording hold it at "passed". It has its own tests (tests/test_rehearsal.py)."""
    patch = mock.patch.object(record_run, 'rehearse', return_value=None)
    patch.start()
    test.addCleanup(patch.stop)


def patch_frequency(test, rehearsal=False):
    if not rehearsal:
        patch_rehearsal(test)
    identity = frequency.script_identity(pathlib.Path(__file__).resolve().parents[1]
                                         / 'benchmarks/scripts/pinned.sh')

    def run(args, *, sampler, env, **kwargs):
        result = subprocess.run(args, env=env, **kwargs)
        if sampler is not None and result.returncode == 0:
            sampler._pin_thread()
            sampler.take()
        return result

    for patch in (mock.patch.object(frequency, 'script_identity', return_value=identity),
                  mock.patch.object(frequency, 'run_pinned', side_effect=run)):
        patch.start()
        test.addCleanup(patch.stop)
