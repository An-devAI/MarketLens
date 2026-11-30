import hashlib
import importlib.util
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from marketlens.evaluation import evaluate
from marketlens.models import AXES, Claim, Company, ReportBundle, ResearchRequest
from marketlens.retrieval import chunk_document
from marketlens.review import (
    build_review,
    evaluate_review,
    export_review,
    load_review,
    question_scaffold,
    save_review,
)


def fixture(prefix, count=30, *, domains=None):
    companies = [Company(name=f'{prefix}{i}', website=f'https://{domain}')
                 for i, domain in enumerate(domains or [f'{prefix.lower()}0.example',
                                                        f'{prefix.lower()}1.example'])]
    evidence = chunk_document(companies[0].name, companies[0].website, 'Fixture',
                              'Fixture pricing is ten dollars.', '2026-01-01')
    claims = [Claim.model_validate(dict(company=companies[i % 2].name, criterion=AXES[i % 5], text=f'Fixture {i}',
                    evidence_ids=[evidence[0].id], quote='ten dollars',
                    kind='unknown' if i % 7 == 0 else 'fact')) for i in range(count)]
    return ReportBundle(request=ResearchRequest(companies=companies), claims=claims,
                        evidence=evidence, warnings=[], manifest={'settings': {'model': 'fixture'}},
                        status='partial')


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.reports = [fixture('A'), fixture('B')]
        self.review = build_review(self.reports)

    def test_custom_sample_never_pads_or_duplicates_records(self):
        with tempfile.TemporaryDirectory() as directory:
            report = export_review([fixture('X', count=15), fixture('Y', count=17)],
                                   directory, dev_count=15, test_count=17)
            self.assertEqual(len(report['records']), 32)
            self.assertEqual(len({r['id'] for r in report['records']}), 32)
            self.assertTrue(all(r['verdict'] is None for r in report['records']))
            self.assertEqual(report['manifest']['split_counts'], {'dev': 15, 'test': 17})

    def test_deterministic_50_and_disjoint_company_groups(self):
        self.assertEqual(self.review, build_review(reversed(self.reports)))
        rows = self.review['records']
        self.assertEqual(len(rows), 50)
        dev, test = ([r for r in rows if r['split'] == s] for s in ('dev', 'test'))
        self.assertEqual((len(dev), len(test)), (20, 30))
        self.assertFalse({r['company'] for r in dev} & {r['company'] for r in test})
        self.assertTrue(all(r['verdict'] is None and not r['reviewer'] for r in rows))
        self.assertEqual(len({r['id'] for r in rows}), 50)

    def test_same_companies_across_runs_cannot_form_heldout_test(self):
        original = fixture('A')
        second = original.model_copy(update={'warnings': ['different report run']})
        with self.assertRaisesRegex(ValueError, 'distinct-company reports'):
            build_review([original, second])

    def test_domains_and_subdomains_connect_differently_named_companies(self):
        for domains in [['a0.example', 'b1.example'], ['help.a0.example', 'b1.example']]:
            with self.subTest(domains=domains), self.assertRaisesRegex(ValueError, 'disjoint'):
                build_review([fixture('A'), fixture('Renamed', domains=domains)])

    def test_transitive_company_groups_cannot_leak(self):
        bridge = fixture('Bridge', domains=['a0.example', 'b0.example'])
        with self.assertRaisesRegex(ValueError, 'disjoint'):
            build_review([fixture('A'), bridge, fixture('B')])

    def test_support_excludes_unknown_and_unclear_is_negative(self):
        review = deepcopy(self.review)
        assertions = [r for r in review['records'] if r['claim']['kind'] != 'unknown']
        for row, verdict in zip(assertions, ['supported', 'unsupported', 'unclear']):
            row.update(verdict=verdict, reviewer='Human test fixture')
        unknown = next(r for r in review['records'] if r['claim']['kind'] == 'unknown')
        unknown.update(verdict='supported', reviewer='Human test fixture')
        result = evaluate_review(review)
        self.assertEqual(result['support_denominator'], 3)
        self.assertEqual(result['support_rate'], 1 / 3)
        self.assertGreater(result['unknown_rate'], 0)
        self.assertEqual(result['coverage'], evaluate_review(self.review)['coverage'])
        self.assertTrue(result['human_review_pending'])
        self.assertEqual(result['human_evidence_gate'], 'pending')

    def test_empty_labels_have_no_quality_score(self):
        result = evaluate_review(self.review)
        self.assertIsNone(result['support_rate'])
        self.assertEqual(result['pending_records'], 50)
        for row in self.review['records']:
            row.update(verdict='unclear', reviewer='Human test fixture')
        self.assertFalse(evaluate_review(self.review)['human_review_pending'])
        self.assertEqual(evaluate_review(self.review)['support_rate'], 0)

    def test_export_freezes_manifest_and_report_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'private'
            exported = export_review(self.reports, output)
            loaded = load_review(output / 'review.json')
            self.assertEqual(exported, loaded)
            self.assertEqual(hashlib.sha256((output / 'corpus.jsonl').read_bytes()).hexdigest(),
                             loaded['manifest']['corpus_sha256'])
            self.assertEqual((output.stat().st_mode & 0o777), 0o700)
            self.assertEqual(len(list((output / 'reports').glob('*.json'))), 2)
            self.assertTrue(all(info['model_config_sha256'] and info['evidence_sha256']
                                and info['model_revision'] is None
                                for info in loaded['manifest']['reports'].values()))
            row = loaded['records'][0]
            row.update(verdict='unclear', reviewer='Human test fixture', notes='Context needs review')
            save_review(output / 'review.json', loaded, expected=exported)
            self.assertEqual(load_review(output / 'review.json')['records'][0]['verdict'], 'unclear')
            with self.assertRaisesRegex(ValueError, 'cannot be overwritten'):
                export_review(self.reports, output)

    def test_load_rejects_changed_archived_report_or_corpus(self):
        for change in ['report', 'corpus']:
            with self.subTest(change=change), tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / 'private'
                export_review(self.reports, output)
                if change == 'report':
                    path = next((output / 'reports').glob('*.json'))
                    data = json.loads(path.read_text())
                    data['claims'][0]['text'] = 'changed after export'
                    path.write_text(json.dumps(data))
                else:
                    (output / 'corpus.jsonl').write_text('changed after export')
                with self.assertRaisesRegex(ValueError, 'hash changed'):
                    load_review(output / 'review.json')

    def test_save_rejects_frozen_fields_invalid_labels_and_missing_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'review.json'
            save_review(path, self.review)
            for change in ['hash', 'claim', 'missing', 'duplicate', 'label', 'reviewer']:
                changed = deepcopy(self.review)
                if change == 'hash':
                    changed['records'][0]['report_sha256'] = 'bad'
                elif change == 'claim':
                    changed['records'][0]['claim']['text'] = 'rewritten'
                elif change == 'missing':
                    changed['records'].pop()
                elif change == 'duplicate':
                    changed['records'][1] = deepcopy(changed['records'][0])
                elif change == 'label':
                    changed['records'][0].update(verdict='certain', reviewer='Tester')
                else:
                    changed['records'][0]['verdict'] = 'supported'
                with self.subTest(change=change), self.assertRaises(ValueError):
                    save_review(path, changed)
            self.assertEqual(load_review(path), self.review)

    def test_question_scaffold_has_no_fabricated_user_labels(self):
        rows = question_scaffold(self.review)
        self.assertEqual(len(rows), 35)
        self.assertEqual(sum(q['split'] == 'dev' for q in rows), 10)
        self.assertEqual(sum(q['category'] == 'unanswerable' for q in rows), 5)
        self.assertTrue(all(q['answerable'] is None and q['relevant_ids'] is None
                            and not q['query'] and not q['reviewer'] for q in rows))
        with self.assertRaisesRegex(ValueError, 'pending'):
            evaluate(self.reports[0].evidence, rows)

    def test_evaluation_keeps_unanswerable_separate(self):
        evidence = self.reports[0].evidence
        company = evidence[0].company
        rows = [{'query': 'pricing', 'company': company, 'split': 'test',
                 'answerable': True, 'relevant_ids': [evidence[0].id]},
                {'query': 'absentword', 'company': company, 'split': 'test',
                 'answerable': False, 'relevant_ids': []}]
        result = evaluate(evidence, rows)['results']['bm25']
        self.assertEqual(result['n'], 1)
        self.assertEqual(result['unanswerable_n'], 1)
        self.assertEqual(result['recall_at_5'], 1)
        self.assertEqual(result['unanswerable_empty_retrieval_rate'], 1)
        rows[0]['company'] = 'different'
        with self.assertRaisesRegex(ValueError, 'another company'):
            evaluate(evidence, rows)

    def test_prepare_kaggle_uses_snapshot_request_and_scans_before_write(self):
        spec = importlib.util.spec_from_file_location('prepare_kaggle', 'scripts/prepare_kaggle.py')
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'dist').mkdir()
            (root / 'dist' / 'fixture.whl').write_bytes(b'fixture wheel')
            snapshot = root / 'sources.json'
            request = self.reports[0].request
            snapshot.write_text(json.dumps({'request': request.model_dump(), 'pages': {}}))
            destination = root / 'staged'
            module.prepare(snapshot, destination, 'user/private-runtime', root=root)
            self.assertEqual(json.loads((destination / 'request.json').read_text()), request.model_dump())
            self.assertEqual((destination / 'sources.json').read_bytes(), snapshot.read_bytes())
            with patch.dict('os.environ', {'TAVILY_API_KEY': 'fixture wheel'}):
                with self.assertRaisesRegex(ValueError, 'Credential detected'):
                    module.prepare(snapshot, root / 'unsafe', 'user/private-runtime', root=root)
            self.assertFalse((root / 'unsafe').exists())


if __name__ == '__main__':
    unittest.main()
