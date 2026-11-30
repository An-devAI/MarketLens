import json
import subprocess
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from marketlens.jobs import JobStore
from marketlens.models import ResearchRequest
from marketlens.runners import FixtureRunner, KaggleConfig, KaggleRunner, validate_report
from marketlens.worker import Worker


def request():
    return ResearchRequest.model_validate_json(Path('examples/request.json').read_text())


def test_dedup_cancel_and_single_active(tmp_path):
    store = JobStore(tmp_path / 'jobs.sqlite')
    first = store.enqueue(request(), runner='fixture', run_nonce='a')
    assert store.enqueue(request(), runner='fixture', run_nonce='b')['id'] == first['id']
    assert store.claim('fixture')['id'] == first['id']
    assert store.claim('fixture') is None
    with pytest.raises(ValueError):
        store.cancel(first['id'])


def test_restart_during_push_never_resubmits(tmp_path):
    store = JobStore(tmp_path / 'jobs.sqlite')
    job = store.enqueue(request(), runner='fixture')
    store.claim('fixture')
    store.transition(job['id'], 'preparing', 'submitting')
    worker = Worker(JobStore(store.path), FixtureRunner())
    assert worker.tick()['state'] == 'ambiguous'
    assert worker.tick()['state'] == 'ambiguous'


def test_fixture_report_end_to_end_and_new_run(tmp_path):
    store = JobStore(tmp_path / 'jobs.sqlite')
    job = store.enqueue(request(), runner='fixture', run_nonce='a')
    assert Worker(store, FixtureRunner()).tick()['state'] == 'succeeded'
    report = tmp_path / 'jobs' / job['id'] / 'report.json'
    assert validate_report(report, job).schema_version == 2
    data = json.loads(report.read_text())
    data['manifest']['job_id'] = 'wrong'
    report.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='job_id'):
        validate_report(report, job)
    second = store.enqueue(request(), runner='fixture', run_nonce='b')
    assert second['id'] != job['id']
    assert store.cancel(second['id'])['state'] == 'cancelled'


def test_download_network_failure_retries_same_job(tmp_path):
    class Flaky(FixtureRunner):
        attempts = 0
        submits = 0

        def submit(self, job):
            self.submits += 1
            return 1

        def download(self, job, output, **kwargs):
            self.attempts += 1
            if self.attempts == 1:
                raise subprocess.TimeoutExpired('download', 1)
            return super().download(job, output, **kwargs)

    store = JobStore(tmp_path / 'jobs.sqlite')
    store.enqueue(request(), runner='fixture')
    runner = Flaky()
    worker = Worker(store, runner)
    assert worker.tick()['state'] == 'running'
    assert Worker(JobStore(store.path), runner).tick()['state'] == 'succeeded'
    assert runner.submits == 1


def test_kaggle_stages_allowlist_only_and_live_secret(tmp_path):
    wheel = tmp_path / 'marketlens.whl'
    wheel.write_bytes(b'test wheel')
    store = JobStore(tmp_path / 'jobs.sqlite')
    job = store.enqueue(request(), wheel_path=wheel)
    calls = []

    def command(args, **kwargs):
        calls.append(args)
        return subprocess.CompletedProcess(args, 0, stdout='ready', stderr='')

    runner = KaggleRunner(KaggleConfig('owner/new-kernel', 'owner/runtime'), command=command)
    out = tmp_path / 'work'
    runtime = runner.prepare(job, out)
    assert {p.name for p in (out / 'runtime').iterdir()} == {
        'marketlens.whl', 'request.json', 'settings.json', 'job.json', 'dataset-metadata.json'}
    notebook = json.loads((out / 'kernel' / 'run.ipynb').read_text())
    code_cells = [cell for cell in notebook['cells'] if cell['cell_type'] == 'code']
    script = '\n'.join(''.join(cell['source']) for cell in code_cells)
    assert 'UserSecretsClient' in script and 'on_event=progress' in script
    for cell in code_cells:
        compile(''.join(cell['source']), 'run.ipynb', 'exec')
    metadata = json.loads((out / 'kernel' / 'kernel-metadata.json').read_text())
    assert metadata['is_private'] is True
    assert metadata['kernel_type'] == 'notebook'
    assert '--public' not in str(calls)
    job.update(runtime=runtime, kernel_version=7)
    assert runner.pinned(job) == 'owner/new-kernel/7'


def test_public_app_read_only_and_local_form_to_report(tmp_path, monkeypatch):
    monkeypatch.setenv('MARKETLENS_OUTPUTS', str(tmp_path))
    public = AppTest.from_string('from marketlens.web import app\napp("demo")').run()
    assert not public.exception
    assert not (tmp_path / 'jobs.sqlite').exists()
    app = AppTest.from_string('from marketlens.web import app\napp("local", "fixture")').run()
    app.text_input[0].set_value('Notion')
    app.text_input[1].set_value('https://www.notion.com')
    app.text_input[2].set_value('Asana')
    app.text_input[3].set_value('https://asana.com')
    next(b for b in app.button if b.label == 'Queue research').click().run()
    assert not app.exception
    store = JobStore(tmp_path / 'jobs.sqlite')
    assert len(store.list()) == 1
    assert Worker(store, FixtureRunner()).tick()['state'] == 'succeeded'
    next(b for b in app.button if b.label == 'Refresh jobs').click().run()
    assert not app.exception
    assert len(app.tabs) >= 3


def test_serve_demo_is_noninteractive_and_never_starts_worker(monkeypatch):
    from marketlens.web import serve

    calls = []
    monkeypatch.setattr(subprocess, 'run', lambda args, **kwargs: calls.append(args))
    monkeypatch.setattr(subprocess, 'Popen', lambda *args, **kwargs: pytest.fail('Demo started worker'))
    serve('demo')
    assert '--server.headless' in calls[0]
    assert '127.0.0.1' in calls[0]
    assert Path(calls[0][4]).is_file()


def test_explicit_gpu_quota_rejection_is_failed_not_ambiguous(tmp_path):
    from marketlens.runners import SubmissionRejected

    class Full(FixtureRunner):
        def submit(self, job):
            raise SubmissionRejected('Maximum batch GPU session count of 2 reached.')

    store = JobStore(tmp_path / 'jobs.sqlite')
    store.enqueue(request(), runner='fixture')
    result = Worker(store, Full()).tick()
    assert result['state'] == 'failed'
    assert 'Maximum batch GPU' in result['error']
    assert store.active() is None


def test_kaggle_cli_error_output_is_explicit_rejection():
    from marketlens.runners import SubmissionRejected

    def command(args, **kwargs):
        return subprocess.CompletedProcess(args, 0,
            stdout='Kernel push error: Maximum batch GPU session count of 2 reached.', stderr='')

    runner = KaggleRunner(KaggleConfig('owner/kernel', 'owner/runtime'), command=command)
    with pytest.raises(SubmissionRejected, match='Maximum batch GPU'):
        runner.submit({'runtime': {'kernel_dir': '/tmp/runtime'}})


def test_resynthesis_stages_frozen_report_and_parent_digest(tmp_path):
    from marketlens.audit import report_digest
    from marketlens.models import ReportBundle

    wheel = tmp_path / 'marketlens.whl'
    wheel.write_bytes(b'fixed report runtime')
    parent = ReportBundle(request=request(), claims=[], evidence=[], warnings=[],
                          manifest={}, status='partial')
    source = tmp_path / 'parent.json'
    source.write_text(parent.model_dump_json())
    store = JobStore(tmp_path / 'jobs.sqlite')
    job = store.enqueue(request(), wheel_path=wheel)
    runner = KaggleRunner(KaggleConfig('owner/kernel', 'owner/runtime', input_report_path=str(source)),
                          command=lambda args, **kwargs: subprocess.CompletedProcess(args, 0, stdout='ready'))
    runtime = runner.prepare(job, tmp_path / 'staging')
    staged = tmp_path / 'staging' / 'runtime'
    identity = json.loads((staged / 'job.json').read_text())
    assert identity['parent_report_sha256'] == report_digest(parent)
    assert (staged / 'input_report.json').read_bytes() == source.read_bytes()
    assert not (staged / 'sources.json').exists()
    assert runtime['collection_mode'] == 'resynthesis'
    notebook = json.loads((tmp_path / 'staging' / 'kernel' / 'run.ipynb').read_text())
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            compile(''.join(cell['source']), 'run.ipynb', 'exec')
