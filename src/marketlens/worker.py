"""Single local worker: python -m marketlens.worker --runner fixture [--once].

Uncertain submissions and timeouts hold the active slot. After inspecting Kaggle,
use --reconcile JOB_ID --kernel-version VERSION to resume polling, never push again.
"""

import argparse
import fcntl
import os
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

from .jobs import JobStore
from .models import ReportBundle
from .report import render
from .runners import (
    POLL_SECONDS,
    TIMEOUT_SECONDS,
    SubmissionRejected,
    make_runner,
    validate_report,
    write_json,
)


def outputs_root():
    return Path(os.environ.get('MARKETLENS_OUTPUTS', 'outputs')).resolve()


@contextmanager
def worker_lock(store):
    """An OS lock cannot expire while a live worker is in an external subprocess."""
    path = store.path.with_suffix(store.path.suffix + '.worker.lock')
    with path.open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Another local worker already holds this queue') from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


class Worker:
    def __init__(self, store, runner, output=None, *, clock=time.time):
        self.store, self.runner, self.clock = store, runner, clock
        self.output = Path(output or store.path.parent / 'jobs').resolve()

    def tick(self):
        with worker_lock(self.store):
            return self._tick()

    def _tick(self):
        job = self.store.active()
        if job and job['runner'] != self.runner.name:
            return job
        if job and job['state'] == 'submitting':
            return self.store.transition(job['id'], 'submitting', 'ambiguous',
                                         error='Worker interrupted during push; never auto-resubmit')
        if job and job['state'] in ('ambiguous', 'timed_out'):
            return job
        if job and job['state'] == 'preparing':
            return self.store.transition(job['id'], 'preparing', 'failed',
                                         error='Preparation interrupted before kernel push')
        if job is None:
            job = self.store.claim(self.runner.name)
            if job is None:
                return None
            output = self.output / job['id']
            output.mkdir(parents=True, exist_ok=True)
            try:
                runtime = self.runner.prepare(job, output)
            except Exception as exc:
                return self.store.transition(job['id'], 'preparing', 'failed',
                                             error=f'Preparation failed: {type(exc).__name__}')
            now = self.clock()
            # Commit this BEFORE any kernel push. No retry boundary includes submit().
            job = self.store.transition(job['id'], 'preparing', 'submitting', runtime=runtime,
                                        submitted=now, deadline=now + TIMEOUT_SECONDS)
            try:
                version = self.runner.submit(job)
                if not isinstance(version, int) or isinstance(version, bool) or version < 1:
                    raise ValueError('Missing exact kernel version')
            except SubmissionRejected as exc:
                return self.store.transition(job['id'], 'submitting', 'failed', error=str(exc))
            except Exception as exc:
                return self.store.transition(job['id'], 'submitting', 'ambiguous',
                                             error=f'Push outcome unknown: {type(exc).__name__}')
            job = self.store.transition(job['id'], 'submitting', 'running', kernel_version=version)
        remaining = job['deadline'] - self.clock()
        if remaining <= 0:
            return self.store.transition(job['id'], 'running', 'timed_out',
                                         error='3600s deadline reached; remote execution may continue')
        try:
            status = self.runner.poll(job, timeout=max(1, min(120, remaining)))
        except Exception:
            # Read failures are retryable; the next tick checks the persisted deadline.
            return job
        if status == 'failed':
            return self.store.transition(job['id'], 'running', 'failed', error='Remote kernel failed')
        if status != 'complete':
            return job
        try:
            remaining = job['deadline'] - self.clock()
            if remaining <= 0:
                return self.store.transition(job['id'], 'running', 'timed_out',
                                             error='Deadline reached before artifact download')
            output = self.output / job['id']
            path = self.runner.download(job, output, timeout=max(1, min(120, remaining)))
        except (subprocess.SubprocessError, OSError):
            # Retry downloads against the SAME pinned version until the persisted deadline.
            return job
        try:
            bundle: ReportBundle = validate_report(path, job)
            # Publish only validated JSON and locally rendered Markdown, never remote HTML.
            write_json(output / 'report.json', bundle.model_dump())
            (output / 'report.md').write_text(render(bundle), encoding='utf-8')
        except Exception as exc:
            return self.store.transition(job['id'], 'running', 'failed',
                                         error=f'Artifact rejected: {type(exc).__name__}')
        return self.store.transition(job['id'], 'running', 'succeeded')

    def reconcile(self, job_id, version):
        if not isinstance(version, int) or isinstance(version, bool) or version < 1:
            raise ValueError('Supply the exact positive kernel version from Kaggle')
        with worker_lock(self.store):
            job = self.store.get(job_id)
            if job['runner'] != self.runner.name:
                raise ValueError('Choose the runner that owns this job')
            if job['state'] not in ('ambiguous', 'timed_out'):
                raise ValueError('Only ambiguous or timed-out jobs can be reconciled')
            if job['kernel_version'] is not None and job['kernel_version'] != version:
                raise ValueError('Cannot replace an already pinned kernel version')
            return self.store.transition(job_id, job['state'], 'running', kernel_version=version,
                                         deadline=self.clock() + TIMEOUT_SECONDS, error='')


def _main(runner='kaggle', *, once=False):
    root = outputs_root()
    worker = Worker(JobStore(root / 'jobs.sqlite'), make_runner(runner), root / 'jobs')
    while True:
        job = worker.tick()
        if once:
            return job
        if job and job['state'] in ('ambiguous', 'timed_out'):
            print(f"Job {job['id']} is {job['state']}; reconcile an exact version before continuing")
            return job
        time.sleep(POLL_SECONDS)


def main(runner='kaggle', *, once=False):
    root = outputs_root()
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'worker-daemon.lock').open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return None
        return _main(runner, once=once)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runner', choices=['kaggle', 'fixture'], default='kaggle')
    parser.add_argument('--once', action='store_true')
    parser.add_argument('--reconcile', metavar='JOB_ID')
    parser.add_argument('--kernel-version', type=int)
    args = parser.parse_args()
    if args.reconcile:
        if args.kernel_version is None:
            parser.error('--reconcile requires --kernel-version')
        root = outputs_root()
        Worker(JobStore(root / 'jobs.sqlite'), make_runner(args.runner), root / 'jobs').reconcile(
            args.reconcile, args.kernel_version)
    else:
        if args.kernel_version is not None:
            parser.error('--kernel-version requires --reconcile')
        main(args.runner, once=args.once)
