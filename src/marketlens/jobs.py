"""Durable local queue. Submission uncertainty deliberately holds the active slot."""

import hashlib
import json
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from .models import ResearchRequest, Settings

ACTIVE_STATES = ('preparing', 'submitting', 'ambiguous', 'running', 'timed_out')
TERMINAL_STATES = ('succeeded', 'failed', 'cancelled')
TRANSITIONS = {
    'queued': {'cancelled'},
    'preparing': {'submitting', 'failed'},
    'submitting': {'running', 'ambiguous', 'failed'},
    'ambiguous': {'running'},
    'running': {'succeeded', 'failed', 'timed_out'},
    'timed_out': {'running'},
}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False)


def sha256(value):
    return hashlib.sha256(value).hexdigest()


def request_sha256(request):
    return sha256(canonical(request.model_dump()).encode())


class JobStore:
    """Each operation owns a connection; BEGIN IMMEDIATE serializes queue mutations."""

    def __init__(self, path='outputs/jobs.sqlite', *, readonly=False):
        self.path = Path(path).resolve()
        self.readonly = readonly
        if not readonly:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.connection() as db:
                db.executescript('''
                    CREATE TABLE IF NOT EXISTS jobs (
                        id TEXT PRIMARY KEY, dedup TEXT NOT NULL UNIQUE,
                        state TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 0,
                        created REAL NOT NULL, updated REAL NOT NULL,
                        request TEXT NOT NULL, settings TEXT NOT NULL,
                        request_sha256 TEXT NOT NULL, wheel_sha256 TEXT NOT NULL,
                        wheel_path TEXT NOT NULL, runner TEXT NOT NULL,
                        kernel_version INTEGER, submitted REAL, deadline REAL,
                        runtime TEXT NOT NULL DEFAULT '{}', error TEXT NOT NULL DEFAULT ''
                    );
                    CREATE UNIQUE INDEX IF NOT EXISTS one_active_job
                        ON jobs(active) WHERE active=1;
                ''')

    @contextmanager
    def connection(self, *, write=False):
        if write and self.readonly:
            raise PermissionError('Public mode is read-only')
        uri = self.path.as_uri() + '?mode=ro' if self.readonly else str(self.path)
        db = sqlite3.connect(uri, uri=self.readonly, timeout=30)
        db.row_factory = sqlite3.Row
        try:
            db.execute('PRAGMA busy_timeout=30000')
            if not self.readonly:
                db.execute('PRAGMA synchronous=FULL')
            if write:
                db.execute('BEGIN IMMEDIATE')
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    @staticmethod
    def decode(row):
        if row is None:
            return None
        job = dict(row)
        for field in ('request', 'settings', 'runtime'):
            job[field] = json.loads(job[field])
        return job

    def enqueue(self, request, settings=None, *, wheel_path=None, runner='kaggle', run_nonce=None):
        request = ResearchRequest.model_validate(request)
        settings = Settings.model_validate(settings or {})
        if runner not in ('kaggle', 'fixture'):
            raise ValueError('Unknown runner')
        if runner == 'kaggle':
            if not wheel_path:
                raise ValueError('Set MARKETLENS_WHEEL to the wheel to run')
            wheel = Path(wheel_path).resolve()
            if wheel.suffix != '.whl' or not wheel.is_file():
                raise ValueError('Wheel must be an existing .whl file')
            wheel_hash, wheel_name = sha256(wheel.read_bytes()), str(wheel)
        else:
            wheel_hash, wheel_name = sha256(b'marketlens-fixture-v1'), ''
        payload = {'request': request.model_dump(), 'settings': settings.model_dump(),
                   'wheel_sha256': wheel_hash, 'runner': runner}
        identity = sha256(canonical(payload).encode())
        if run_nonce is not None and (not isinstance(run_nonce, str) or not run_nonce
                                      or len(run_nonce) > 128):
            raise ValueError('New-run nonce must be a nonempty string up to 128 characters')
        digest = identity if run_nonce is None else identity + ':' + sha256(run_nonce.encode())
        now = time.time()
        with self.connection(write=True) as db:
            existing = db.execute(
                'SELECT * FROM jobs WHERE dedup=? OR '
                "((dedup=? OR dedup LIKE ?) AND (active=1 OR state='queued')) "
                'ORDER BY created DESC LIMIT 1', (digest, identity, identity + ':%')).fetchone()
            if existing:
                return self.decode(existing)
            job_id = uuid.uuid4().hex
            db.execute('''INSERT INTO jobs
                (id,dedup,state,created,updated,request,settings,request_sha256,
                 wheel_sha256,wheel_path,runner) VALUES (?,?,?,?,?,?,?,?,?,?,?)''',
                       (job_id, digest, 'queued', now, now, canonical(request.model_dump()),
                        canonical(settings.model_dump()), request_sha256(request),
                        wheel_hash, wheel_name, runner))
            return self.decode(db.execute('SELECT * FROM jobs WHERE id=?', (job_id,)).fetchone())

    def cancel(self, job_id):
        return self.transition(job_id, 'queued', 'cancelled')

    def get(self, job_id):
        with self.connection() as db:
            job = self.decode(db.execute('SELECT * FROM jobs WHERE id=?', (job_id,)).fetchone())
        if job is None:
            raise KeyError(job_id)
        return job

    def list(self):
        with self.connection() as db:
            return [self.decode(row) for row in
                    db.execute('SELECT * FROM jobs ORDER BY created DESC, id DESC')]

    def active(self):
        with self.connection() as db:
            return self.decode(db.execute('SELECT * FROM jobs WHERE active=1').fetchone())

    def claim(self, runner):
        with self.connection(write=True) as db:
            if db.execute('SELECT 1 FROM jobs WHERE active=1').fetchone():
                return None
            row = db.execute("SELECT id FROM jobs WHERE state='queued' AND runner=? "
                             'ORDER BY created,id LIMIT 1', (runner,)).fetchone()
            if row is None:
                return None
            db.execute("UPDATE jobs SET state='preparing',active=1,updated=? WHERE id=?",
                       (time.time(), row['id']))
            return self.decode(db.execute('SELECT * FROM jobs WHERE id=?', (row['id'],)).fetchone())

    def transition(self, job_id, expected, state, **fields):
        if state not in TRANSITIONS.get(expected, set()):
            raise ValueError(f'Invalid transition {expected} -> {state}')
        allowed = {'runtime', 'kernel_version', 'submitted', 'deadline', 'error'}
        if not set(fields) <= allowed:
            raise ValueError('Unknown job fields')
        if 'runtime' in fields:
            fields['runtime'] = canonical(fields['runtime'])
        fields.update(state=state, active=int(state in ACTIVE_STATES), updated=time.time())
        with self.connection(write=True) as db:
            sql = ','.join(f'{key}=?' for key in fields)
            changed = db.execute(f'UPDATE jobs SET {sql} WHERE id=? AND state=?',
                                 (*fields.values(), job_id, expected)).rowcount
            if changed != 1:
                raise ValueError('Job changed concurrently or has unexpected state')
        return self.get(job_id)
