"""Frozen private review scaffolds; only a human supplies semantic judgments."""

import hashlib
import itertools
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

from .audit import report_digest
from .models import AXES, ReportBundle
from .storage import atomic_json

EDITABLE = frozenset({'verdict', 'reviewer', 'notes'})
VERDICTS = (None, 'supported', 'unsupported', 'unclear')


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _frozen(review):
    return {key: ([{k: v for k, v in row.items() if k not in EDITABLE}
                   for row in value] if key == 'records' else value)
            for key, value in review.items() if key != 'frozen_sha256'}


def validate_review(review, expected=None):
    """Reject changed identities, missing/duplicate records, and invalid human labels."""
    if not isinstance(review, dict) or review.get('schema_version') != 1:
        raise ValueError('Unsupported review schema')
    if not isinstance(review.get('records'), list) or not review['records']:
        raise ValueError('Review must contain records')
    if any(not isinstance(row, dict) or not isinstance(row.get('claim'), dict)
           for row in review['records']):
        raise ValueError('Invalid review record structure')
    if review.get('frozen_sha256') != _digest(_frozen(review)):
        raise ValueError('Frozen review identity or report hash changed')
    if expected is not None and _frozen(review) != _frozen(expected):
        raise ValueError('Review must preserve all frozen fields and record positions')
    manifest = review.get('manifest', {})
    reports = manifest.get('reports', {})
    seen = set()
    report_splits: dict[str, str] = {}
    for row in review['records']:
        if not isinstance(row, dict) or not EDITABLE <= row.keys():
            raise ValueError('Missing human review fields')
        report_sha256 = row.get('report_sha256')
        if not isinstance(report_sha256, str):
            raise ValueError('Report hash must be a string')
        key = (report_sha256, row.get('record'))
        if key in seen or type(key[1]) is not int or key[1] < 0:
            raise ValueError('Duplicate or invalid record identity')
        seen.add(key)
        if row.get('id') != f'{key[0]}:{key[1]}' or key[0] not in reports:
            raise ValueError('Record belongs to an unknown report')
        if row.get('split') not in ('dev', 'test'):
            raise ValueError('Invalid review split')
        previous = report_splits.setdefault(key[0], row['split'])
        if previous != row['split']:
            raise ValueError('A report/company group must not cross splits')
        if row.get('verdict') not in VERDICTS:
            raise ValueError('Verdict must be supported, unsupported, unclear, or null')
        if not isinstance(row['reviewer'], str) or not isinstance(row['notes'], str):
            raise ValueError('Reviewer and notes must be strings')
        if row['verdict'] is not None and not row['reviewer'].strip():
            raise ValueError('A human verdict requires a reviewer identity')
        if row.get('company') != row.get('claim', {}).get('company'):
            raise ValueError('Record company does not match claim')
    dev_reports = [reports[key] for key, split in report_splits.items() if split == 'dev']
    test_reports = [reports[key] for key, split in report_splits.items() if split == 'test']
    for left, right in itertools.product(dev_reports, test_reports):
        if ({name.strip().casefold() for name in left['companies']}
                & {name.strip().casefold() for name in right['companies']} or any(
                    a == b or a.endswith('.' + b) or b.endswith('.' + a)
                    for a in left['company_domains'] for b in right['company_domains'])):
            raise ValueError('Company/domain groups overlap across splits')
    if manifest.get('split_counts') != {s: sum(r['split'] == s for r in review['records'])
                                       for s in ('dev', 'test')}:
        raise ValueError('Frozen split counts do not match records')
    return review


def load_review(path):
    """Load a review and check its frozen identity (including adjacent manifest, if present)."""
    path = Path(path)
    review = validate_review(json.loads(path.read_text()))
    manifest_path = path.with_name('manifest.json')
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest != dict(review['manifest'], review_frozen_sha256=review['frozen_sha256']):
            raise ValueError('Review differs from its frozen manifest')
    archive = path.with_name('reports')
    if archive.is_dir():
        corpus_path = path.with_name('corpus.jsonl')
        if (not corpus_path.is_file() or hashlib.sha256(corpus_path.read_bytes()).hexdigest()
                != review['manifest']['corpus_sha256']):
            raise ValueError('Frozen corpus hash changed or corpus is missing')
        bundles = {}
        for key in review['manifest']['reports']:
            report_path = archive / f'{key}.json'
            if not report_path.is_file():
                raise ValueError('Frozen report copy is missing')
            bundle = _read_report(report_path)
            if report_digest(bundle) != key:
                raise ValueError('Frozen report hash changed')
            bundles[key] = bundle
        for row in review['records']:
            bundle = bundles[row['report_sha256']]
            if row['record'] >= len(bundle.claims):
                raise ValueError('Review record is outside frozen report')
            claim = bundle.claims[row['record']]
            evidence = {e.id: e.model_dump() for e in bundle.evidence}
            cited = [evidence[eid] for eid in claim.evidence_ids if eid in evidence]
            if row['claim'] != claim.model_dump() or row['evidence'] != cited:
                raise ValueError('Review record differs from frozen report')
    return review


def save_review(path, review, *, expected=None):
    """Save human fields only, against the existing file or an explicit frozen scaffold."""
    path = Path(path)
    current = load_review(path) if path.exists() else None
    validate_review(review, expected=current if current is not None else expected)
    if expected is not None:
        validate_review(review, expected=expected)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(path, review)
    path.chmod(0o600)
    return review


def _read_report(value):
    if isinstance(value, ReportBundle):
        return value
    path = Path(value)
    if path.is_dir():
        path /= 'report.json'
    return ReportBundle.model_validate_json(path.read_text())


def _corpus(bundles):
    evidence: dict[str, dict] = {}
    for bundle in bundles:
        for item in bundle.evidence:
            row = item.model_dump()
            if item.id in evidence and evidence[item.id] != row:
                raise ValueError('Evidence ID collision across frozen reports')
            evidence[item.id] = row
    return ''.join(json.dumps(evidence[key], sort_keys=True) + '\n' for key in sorted(evidence))


def build_review(reports, dev_count=20, test_count=30):
    """Sample actual records with disjoint connected company/domain groups.

    Reports sharing a company name or website domain (including subdomains)
    form one indivisible group, transitively. No group may cross splits.
    """
    bundles = {report_digest(bundle): bundle for bundle in map(_read_report, reports)}
    if dev_count < 1 or test_count < 1:
        raise ValueError('Both split sizes must be positive')
    keys = sorted(bundles)
    parents = {key: key for key in keys}

    def find(key):
        while parents[key] != key:
            key = parents[key]
        return key

    identities = {}
    for key in keys:
        companies = bundles[key].request.companies
        identities[key] = ({c.name.strip().casefold() for c in companies},
                           {(urlsplit(c.website).hostname or '').lower().removeprefix('www.')
                            for c in companies})
    for left, right in itertools.combinations(keys, 2):
        names_a, domains_a = identities[left]
        names_b, domains_b = identities[right]
        overlap = names_a & names_b or any(
            a == b or a.endswith('.' + b) or b.endswith('.' + a)
            for a in domains_a for b in domains_b)
        if overlap:
            parents[find(right)] = find(left)
    groups: dict[str, list[str]] = {}
    for key in keys:
        groups.setdefault(find(key), []).append(key)
    states: dict[tuple[int, int], tuple[list[str], list[str]]] = {(0, 0): ([], [])}
    for group in sorted(groups.values()):
        size = sum(len(bundles[key].claims) for key in group)
        next_states = dict(states)
        for (dev, test), (dev_keys, test_keys) in states.items():
            next_states.setdefault((min(dev_count, dev + size), test),
                                   (dev_keys + group, test_keys))
            next_states.setdefault((dev, min(test_count, test + size)),
                                   (dev_keys, test_keys + group))
        states = next_states
    if (dev_count, test_count) not in states:
        raise ValueError('Insufficient disjoint company/domain groups for dev/test; supply distinct-company reports (default: 20 dev / 30 test records)')
    dev_keys, test_keys = states[(dev_count, test_count)]
    records = []
    report_info = {}
    for split, selected, count in [('dev', dev_keys, dev_count), ('test', test_keys, test_count)]:
        candidates = []
        for key in selected:
            bundle = bundles[key]
            settings = bundle.manifest.get('settings', {})
            report_info[key] = {
                'report_sha256': key,
                'companies': [c.name for c in bundle.request.companies],
                'company_domains': sorted(identities[key][1]),
                'model': settings.get('model'),
                'model_revision': bundle.manifest.get('model_revision'),
                'model_config_sha256': _digest(settings),
                'model_weights_sha256': bundle.manifest.get('model_weights_sha256'),
                'embedding': settings.get('embedding'),
                'embedding_revision': bundle.manifest.get('embedding_revision'),
                'source_snapshot_sha256': bundle.manifest.get('source_snapshot_hash'),
                'evidence_sha256': _digest([e.model_dump() for e in bundle.evidence]),
                'sources': [{'id': e.id, 'content_hash': e.content_hash,
                             'text_sha256': hashlib.sha256(e.text.encode()).hexdigest()}
                            for e in bundle.evidence],
            }
            evidence = {e.id: e.model_dump() for e in bundle.evidence}
            for index, claim in enumerate(bundle.claims):
                candidates.append({'id': f'{key}:{index}', 'report_sha256': key,
                    'record': index, 'company': claim.company, 'split': split,
                    'claim': claim.model_dump(),
                    'evidence': [evidence[eid] for eid in claim.evidence_ids if eid in evidence],
                    'verdict': None, 'reviewer': '', 'notes': ''})
        records.extend(sorted(candidates, key=lambda row: _digest(row['id']))[:count])
    company_sets = [{r['company'].casefold() for r in records if r['split'] == s}
                    for s in ('dev', 'test')]
    manifest = {'schema_version': 1, 'sampling': 'sha256 order; connected company/domain groups isolated',
                'split_unit': 'connected report/company/domain group',
                'split_counts': {'dev': dev_count, 'test': test_count},
                'repeated_companies_across_splits': sorted(set.intersection(*company_sets)),
                'reports': report_info,
                'corpus_sha256': hashlib.sha256(_corpus(
                    [bundles[key] for key in sorted(report_info)]).encode()).hexdigest(),
                'human_evidence': 'pending; no default human verdicts',
                'limitations': 'Private report runs with company/domain-held-out splits; not an external benchmark. Missing revisions remain null; model_config_sha256 is not a weights hash.'}
    review = {'schema_version': 1, 'manifest': manifest, 'records': records}
    review['frozen_sha256'] = _digest(_frozen(review))
    return validate_review(review)


def question_scaffold(review):
    """35 empty user-label slots: 10 dev, 20 test, 5 proposed unanswerable test cases."""
    validate_review(review)
    rows = []
    for split, count, category in [('dev', 10, 'answerable'), ('test', 20, 'answerable'),
                                    ('test', 5, 'unanswerable')]:
        pool = [r for r in review['records'] if r['split'] == split]
        for index, record in zip(range(count), itertools.cycle(pool)):
            rows.append({'id': f'{split}-{category}-{index + 1:02d}', 'split': split,
                'category': category, 'report_sha256': record['report_sha256'],
                'company': record['company'], 'query': '', 'answerable': None,
                'relevant_ids': None, 'reviewer': '',
                'label_status': 'pending', 'review_frozen_sha256': review['frozen_sha256']})
    return rows


def export_review(reports, output, *, dev_count=20, test_count=30):
    """Write a private immutable sample, frozen report copies, and unlabeled questions.

    reports: iterable of report.json paths, report directories, or ReportBundle.
    output: private directory (normally outputs/review). Existing exports cannot
    be overwritten. Returns the review dictionary for CLI/UI use.
    """
    bundles = [_read_report(value) for value in reports]
    review = build_review(bundles, dev_count=dev_count, test_count=test_count)
    target = Path(output)
    target.mkdir(parents=True, exist_ok=True, mode=0o700)
    if any(target.iterdir()):
        raise ValueError('Export destination must be empty; frozen exports cannot be overwritten')
    target.chmod(0o700)
    snapshots = target / 'reports'
    snapshots.mkdir(mode=0o700)
    for bundle in bundles:
        key = report_digest(bundle)
        if key in review['manifest']['reports']:
            atomic_json(snapshots / f'{key}.json', bundle.model_dump())
    corpus = _corpus([bundle for bundle in bundles
                      if report_digest(bundle) in review['manifest']['reports']])
    (target / 'corpus.jsonl').write_text(corpus)
    atomic_json(target / 'manifest.json', dict(review['manifest'],
                                             review_frozen_sha256=review['frozen_sha256']))
    save_review(target / 'review.json', review)
    (target / 'questions.jsonl').write_text(''.join(json.dumps(q) + '\n' for q in question_scaffold(review)))
    for path in target.rglob('*'):
        if path.is_file():
            os.chmod(path, 0o600)
    return review


def evaluate_review(review, split=None):
    """Support among human-labeled assertions; coverage/unknown are independent.

    Unclear is a reviewed negative. Unknown records never enter support-rate's
    denominator. Partial labels are provisional and never pass the human gate.
    """
    if isinstance(review, (str, Path)):
        review = load_review(review)
    validate_review(review)
    if split not in (None, 'dev', 'test'):
        raise ValueError('Invalid review split')
    rows = [r for r in review['records'] if split is None or r['split'] == split]
    assertions = [r for r in rows if r['claim']['kind'] != 'unknown']
    labeled = [r for r in assertions if r['verdict'] is not None]
    supported = sum(r['verdict'] == 'supported' for r in labeled)
    covered = {(r['report_sha256'], r['company'], r['claim']['criterion']) for r in assertions}
    reports = {r['report_sha256'] for r in rows}
    total_cells = sum(len(review['manifest']['reports'][key]['companies']) * len(AXES)
                      for key in reports)
    missing = sum(r['verdict'] is None for r in rows)
    return {'split': split or 'all', 'records': len(rows), 'assertions': len(assertions),
            'reviewed_assertions': len(labeled), 'supported': supported,
            'support_rate': supported / len(labeled) if labeled else None,
            'support_denominator': len(labeled), 'unknown': len(rows) - len(assertions),
            'unknown_rate': (len(rows) - len(assertions)) / len(rows) if rows else None,
            'covered_cells': len(covered), 'total_cells': total_cells,
            'coverage': len(covered) / total_cells if total_cells else None,
            'pending_records': missing, 'human_review_pending': bool(missing) or not rows,
            'human_evidence_gate': 'pending' if missing or not rows else 'complete',
            'note': 'Support rate is provisional until human review is complete; unknown excluded, unclear not supported. Coverage measures sampled cells independently. Coding-agent/model labels are not independent human evidence.'}
