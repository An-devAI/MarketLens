"""Allowlisted private Kaggle staging and an offline runner for local validation.

Configure KAGGLE_KERNEL=owner/new-kernel, KAGGLE_DATASET=owner/runtime-prefix,
MARKETLENS_WHEEL=/absolute/path.whl. Credentials stay in the local Kaggle CLI.
Each job gets a NEW private runtime dataset; datasets are never updated/reused.
"""

import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from .jobs import canonical, request_sha256, sha256
from .models import ReportBundle, ResearchRequest, Settings

POLL_SECONDS = 15
TIMEOUT_SECONDS = 3600
IDENTIFIER = re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]*/[A-Za-z0-9][A-Za-z0-9_-]*\Z')


class SubmissionUncertain(RuntimeError):
    """A kernel push may have been accepted; it must never be retried."""


def identifier(value):
    if not IDENTIFIER.fullmatch(value):
        raise ValueError('Configure a Kaggle owner/slug without a version or URL')
    return value


def artifact_binding(job):
    return {'job_id': job['id'], 'request_sha256': job['request_sha256'],
            'wheel_sha256': job['wheel_sha256']}


def validate_report(path, job):
    """Validate schema, actual request, and independent execution identity."""
    bundle = ReportBundle.model_validate_json(Path(path).read_text(encoding='utf-8'))
    if request_sha256(bundle.request) != job['request_sha256']:
        raise ValueError('Report request does not match the job')
    for key, value in artifact_binding(job).items():
        if bundle.manifest.get(key) != value:
            raise ValueError(f'Report {key} does not match the job')
    return bundle


def write_json(path, data):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(canonical(data), encoding='utf-8')
    temp.replace(path)


# No host environment, credentials, secret names, or account identifiers are embedded.
KERNEL_SCRIPT = '''import hashlib, json, os, subprocess, sys
from pathlib import Path
os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN'] = '1'
expected = EXPECTED_BINDING
candidates = []
for path in Path('/kaggle/input').rglob('job.json'):
    if json.loads(path.read_text()) == expected:
        candidates.append(path.parent)
if len(candidates) != 1:
    raise RuntimeError('Expected exactly one matching private runtime dataset')
root = candidates[0]
wheels = list(root.glob('*.whl'))
if len(wheels) != 1 or hashlib.sha256(wheels[0].read_bytes()).hexdigest() != expected['wheel_sha256']:
    raise RuntimeError('Wheel identity mismatch')
subprocess.run([sys.executable, '-m', 'pip', 'install', str(wheels[0]) + '[research]'], check=True)
from marketlens.models import ResearchRequest, Settings
from marketlens.pipeline import run_research
from marketlens.report import render
request = ResearchRequest.model_validate_json((root / 'request.json').read_text())
canonical = json.dumps(request.model_dump(), sort_keys=True, separators=(',', ':'), ensure_ascii=False)
if hashlib.sha256(canonical.encode()).hexdigest() != expected['request_sha256']:
    raise RuntimeError('Request identity mismatch')
settings = Settings.model_validate_json((root / 'settings.json').read_text())
from kaggle_secrets import UserSecretsClient
os.environ['TAVILY_API_KEY'] = UserSecretsClient().get_secret('TAVILY_API_KEY')
bundle = run_research(request, settings, '/kaggle/working/result')
bundle.manifest.update(expected)
Path('/kaggle/working/report.json').write_text(bundle.model_dump_json(), encoding='utf-8')
Path('/kaggle/working/report.md').write_text(render(bundle), encoding='utf-8')
'''


@dataclass(frozen=True)
class KaggleConfig:
    kernel: str
    dataset: str
    executable: str = 'kaggle'

    def __post_init__(self):
        identifier(self.kernel)
        identifier(self.dataset)
        if self.kernel.split('/')[0] != self.dataset.split('/')[0]:
            raise ValueError('Kernel and runtime dataset must use the same owner')
        if len(self.dataset.split('/')[1]) > 40:
            raise ValueError('Runtime dataset prefix must be at most 40 characters')

    @classmethod
    def from_env(cls):
        return cls(os.environ.get('KAGGLE_KERNEL') or
                   os.environ.get('MARKETLENS_KAGGLE_KERNEL', ''),
                   os.environ.get('KAGGLE_DATASET') or
                   os.environ.get('MARKETLENS_KAGGLE_DATASET', ''),
                   os.environ.get('MARKETLENS_KAGGLE_CLI', 'kaggle'))


class KaggleRunner:
    name = 'kaggle'

    def __init__(self, config=None, *, command=subprocess.run,
                 sleep=time.sleep, clock=time.time):
        self.config = config or KaggleConfig.from_env()
        self.command, self.sleep, self.clock = command, sleep, clock

    def cli(self, *args, timeout=120):
        # Arrays only, checked return codes, bounded waits, no shell or command strings.
        result = self.command([self.config.executable, *map(str, args)], check=True,
                              capture_output=True, text=True, timeout=timeout, shell=False)
        return result.stdout

    def prepare(self, job, output):
        ResearchRequest.model_validate(job['request'])
        Settings.model_validate(job['settings'])
        wheel = Path(job['wheel_path'])
        if sha256(wheel.read_bytes()) != job['wheel_sha256']:
            raise ValueError('Wheel changed since enqueue; build/enqueue a new job')
        dataset_id = self.config.dataset + '-' + job['id'][:16]
        identifier(dataset_id)
        runtime = Path(output) / 'runtime'
        kernel = Path(output) / 'kernel'
        runtime.mkdir(parents=True, exist_ok=False)
        kernel.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(wheel, runtime / wheel.name)
        write_json(runtime / 'request.json', job['request'])
        write_json(runtime / 'settings.json', job['settings'])
        write_json(runtime / 'job.json', artifact_binding(job))
        write_json(runtime / 'dataset-metadata.json', {
            'id': dataset_id, 'title': dataset_id.split('/')[1],
            'licenses': [{'name': 'other'}]})
        # CLI defaults to private; --public is deliberately absent. Only this directory uploads.
        self.cli('datasets', 'create', '-p', runtime, '--dir-mode', 'skip')
        ready_by = self.clock() + 600
        while True:
            status = self.cli('datasets', 'status', dataset_id).lower()
            if re.search(r'\bready\b', status):
                break
            if re.search(r'\b(error|failed)\b', status) or self.clock() >= ready_by:
                raise RuntimeError('Private dataset failed to become ready')
            self.sleep(POLL_SECONDS)
        write_json(kernel / 'kernel-metadata.json', {
            'id': self.config.kernel, 'title': self.config.kernel.split('/')[1],
            'code_file': 'run.py', 'language': 'python', 'kernel_type': 'script',
            'is_private': True, 'enable_gpu': True, 'enable_internet': True,
            'dataset_sources': [dataset_id], 'competition_sources': [], 'kernel_sources': []})
        script = KERNEL_SCRIPT.replace('EXPECTED_BINDING', repr(artifact_binding(job)))
        (kernel / 'run.py').write_text(script, encoding='utf-8')
        return {'kernel': self.config.kernel, 'dataset': dataset_id, 'kernel_dir': str(kernel)}

    def submit(self, job):
        try:
            output = self.cli('kernels', 'push', '-p', job['runtime']['kernel_dir'],
                              '--timeout', str(TIMEOUT_SECONDS))
            match = re.search(r'Kernel version (\d+) successfully pushed', output)
            if not match or int(match[1]) < 1:
                raise SubmissionUncertain('Push returned no unambiguous version number')
            return int(match[1])
        except (subprocess.SubprocessError, OSError) as exc:
            raise SubmissionUncertain('Push result unknown; reconcile exact version manually') from exc

    @staticmethod
    def pinned(job):
        kernel = identifier(job['runtime']['kernel'])
        version = job['kernel_version']
        if not isinstance(version, int) or isinstance(version, bool) or version < 1:
            raise ValueError('An exact kernel version is required')
        return f'{kernel}/{version}'

    def poll(self, job, *, timeout=120):
        output = self.cli('kernels', 'status', self.pinned(job), timeout=timeout)
        match = re.search(r'has status [\"\']([A-Za-z_.]+)[\"\']', output)
        if not match:
            raise ValueError('Unrecognized Kaggle status response')
        status = match[1].lower().rsplit('.', 1)[-1]
        if status in ('complete', 'error', 'failed', 'cancelled', 'canceled'):
            return 'complete' if status == 'complete' else 'failed'
        if status not in ('queued', 'running', 'pending', 'initializing'):
            raise ValueError('Unrecognized Kaggle kernel state')
        return 'running'

    def download(self, job, output, *, timeout=120):
        target = Path(output) / 'download'
        target.mkdir(parents=True, exist_ok=True)
        self.cli('kernels', 'output', self.pinned(job), '-p', target,
                 '--file-pattern', r'^report\.(json|md)$', '--force', timeout=timeout)
        return target / 'report.json'


class FixtureRunner:
    """Synthetic, CPU-only pipeline; never imports CUDA models or calls Kaggle."""

    name = 'fixture'

    def prepare(self, job, output):
        return {'fixture': True}

    def submit(self, job):
        return 1

    def poll(self, job, *, timeout=120):
        return 'complete'

    def download(self, job, output, *, timeout=120):
        from .demo import DemoModel, DemoSearch
        from .pipeline import run_research
        bundle = run_research(ResearchRequest.model_validate(job['request']),
                              Settings(retrieval='bm25', rounds=0),
                              Path(output) / 'fixture', DemoSearch(), DemoModel(), graph=True)
        bundle.manifest.update(artifact_binding(job))
        bundle.warnings.append('SYNTHETIC fixture: not factual company research')
        target = Path(output) / 'download'
        target.mkdir(parents=True, exist_ok=True)
        write_json(target / 'report.json', bundle.model_dump())
        return target / 'report.json'


def make_runner(name):
    if name == 'fixture':
        return FixtureRunner()
    if name == 'kaggle':
        return KaggleRunner()
    raise ValueError('Runner must be kaggle or fixture')
