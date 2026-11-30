"""Source provenance regressions, with no network or optional collection packages."""

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from marketlens.collection import SnapshotSearch, collect_sources
from marketlens.models import ResearchRequest
from marketlens.providers import TavilySearch


class MemoryCache:
    def __init__(self):
        self.values = {}

    def get(self, key):
        return self.values.get(key)

    def put(self, key, value):
        self.values[key] = value


def provider(cache=None):
    search = TavilySearch.__new__(TavilySearch)
    search.cache = cache or MemoryCache()
    search.calls = 0
    search.limit = 10
    return search


@contextmanager
def web(pages, extract=None):
    requests = []

    class Response:
        def __init__(self, status, body):
            self.is_redirect = status == 302
            self.headers = {'location': body} if self.is_redirect else {}
            self.body = body

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def raise_for_status(self):
            pass

        def iter_bytes(self):
            yield self.body.encode()

    class Client:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def stream(self, method, url):
            requests.append(url)
            return Response(*pages[url])

    with patch.dict('sys.modules', {
        'httpx': SimpleNamespace(Client=Client),
        'trafilatura': SimpleNamespace(extract=extract or (lambda raw, **kwargs: raw)),
    }), patch('marketlens.providers.public_url') as public:
        yield requests, public


def test_redirect_provenance_survives_string_fetch_and_cache():
    search = provider()
    start, final = 'https://vendor.test/start', 'https://vendor.test/pricing'
    with web({start: (302, '/pricing'), final: (200, 'Annual plan')}) as (requests, public):
        assert search.fetch(start) == 'Annual plan'
        assert hasattr(search, 'fetch_document'), 'fetch must retain redirect and time metadata'
        document = search.fetch_document(start)
        assert document['requested_url'] == start
        assert document['final_url'] == final
        assert document['redirect_chain'] == [start, final]
        assert search.fetch_metadata(start)['fetched_at'] == document['fetched_at']
        assert requests == [start, final]
        assert [call.args[0] for call in public.call_args_list] == [start, final]


def test_legacy_page_cache_is_not_trusted():
    search = provider()
    url = 'https://vendor.test/pricing'
    search.cache.put('page:' + url, 'stale legacy content')
    with web({url: (200, 'Current content')}) as (requests, _):
        assert search.fetch(url) == 'Current content'
        assert requests == [url]


@pytest.mark.parametrize('destination', ['https://external.test/page', 'https://community.vendor.test/post'])
def test_collection_excludes_final_redirect_domain(tmp_path, destination):
    class Search:
        calls = 0

        def search(self, query):
            return [{'url': 'https://vendor.test/start', 'title': 'Misleading'}]

        def fetch(self, url):
            return 'Untrusted text'

        def fetch_document(self, url):
            return {'text': self.fetch(url), 'requested_url': url, 'final_url': destination,
                    'redirect_chain': [url, destination],
                    'fetched_at': '2026-11-29T00:00:00+00:00'}

    request = ResearchRequest.model_validate({'companies': [{'name': 'Vendor', 'website': 'https://vendor.test'}, {'name': 'Other', 'website': 'https://other.test'}]})
    data = collect_sources(request, tmp_path, search=Search())
    assert data['pages'] == {}, 'Disallowed redirect targets must never be admitted'
    assert data['excluded_sources']


def test_page_cache_ttl_keeps_real_fetch_time():
    search = provider()
    url = 'https://vendor.test/page'
    with web({url: (200, 'Original text')}) as (requests, _):
        assert hasattr(search, 'fetch_document'), 'metadata API is required'
        original = search.fetch_document(url)
        fetched = datetime.fromisoformat(original['fetched_at'])
        with patch('marketlens.providers.datetime', wraps=datetime) as clock:
            clock.now.return_value = fetched + timedelta(hours=23)
            assert search.fetch_document(url) == original
            assert len(requests) == 1
            clock.now.return_value = fetched + timedelta(hours=24)
            refreshed = search.fetch_document(url)
            assert refreshed['fetched_at'] != original['fetched_at']
            assert len(requests) == 2


def test_refresh_bypasses_search_and_page_cache():
    search = provider()
    search.client = SimpleNamespace(search=lambda **kwargs: {'results': [{'url': 'https://vendor.test/new'}]})
    url = 'https://vendor.test/page'
    with web({url: (200, 'A page')}) as (requests, _):
        search.search('pricing')
        search.fetch_document(url)
        search.search('pricing')
        search.fetch_document(url)
        assert search.calls == 1
        assert len(requests) == 1
        search.refresh_sources = True
        search.search('pricing')
        search.fetch_document(url)
        assert search.calls == 2
        assert len(requests) == 2


@pytest.mark.parametrize('age', [timedelta(hours=24), timedelta(days=7), timedelta(hours=-1)])
def test_search_cache_expired_or_future_entries_are_ignored(age):
    search = provider()
    search.cache.put('search:pricing', {
        'schema_version': 2, 'results': [{'url': 'old'}],
        'fetched_at': (datetime.now(timezone.utc) - age).isoformat(),
    })
    search.client = SimpleNamespace(search=lambda **kwargs: {'results': [{'url': 'new'}]})
    assert search.search('pricing') == [{'url': 'new'}]
    assert search.calls == 1


def test_search_legacy_cache_is_ignored_and_fresh_empty_results_are_reused():
    search = provider()
    search.cache.put('search:pricing', [{'url': 'legacy'}])
    search.client = SimpleNamespace(search=lambda **kwargs: {'results': []})
    assert search.search('pricing') == []
    assert search.search('pricing') == []
    assert search.calls == 1


def test_redirect_to_private_network_is_checked_before_request():
    search = provider()
    url = 'https://vendor.test/page'
    with web({url: (302, 'https://127.0.0.1/private')}) as (requests, public):
        public.side_effect = [url, ValueError('Private network destinations are blocked')]
        with pytest.raises(ValueError, match='Private network'):
            search.fetch_document(url)
        assert requests == [url]
        assert search.cache.get('page:' + url) is None


def test_minimal_document_provider_and_content_identity():
    from marketlens.source_policy import fetch_source_document

    url, final = 'https://vendor.test/start', 'https://vendor.test/page'
    page = {'text': 'Accurate quote', 'final_url': final, 'fetched_at': '2020-01-01T00:00:00+00:00'}
    search = SimpleNamespace(fetch_document=lambda requested: dict(page))
    document = fetch_source_document(search, url)
    assert document['requested_url'] == url
    assert document['redirect_chain'] == [url, final]
    assert len(document['content_hash']) == 64
    assert document['source_id'] == fetch_source_document(search, url)['source_id']
    page['text'] = 'Changed quote'
    updated = fetch_source_document(search, url)
    assert updated['content_hash'] != document['content_hash']
    assert updated['source_id'] != document['source_id']


@pytest.mark.parametrize('style', ['method', 'dict', 'direct'])
def test_string_provider_metadata_preserves_original_time(style):
    from marketlens.source_policy import fetch_source_document

    url = 'https://vendor.test/page'
    metadata = {'final_url': url, 'fetched_at': '2020-01-01T00:00:00+00:00'}
    search = SimpleNamespace(fetch=lambda requested: 'Stored text')
    if style == 'method':
        search.fetch_metadata = lambda requested: metadata
    else:
        search.metadata = {url: metadata} if style == 'dict' else metadata
    assert fetch_source_document(search, url)['fetched_at'] == metadata['fetched_at']


def snapshot_fixture(tmp_path, version=2):
    import json

    request = ResearchRequest.model_validate({
        'companies': [{'name': 'Vendor', 'website': 'https://vendor.test'},
                      {'name': 'Other', 'website': 'https://other.test'}],
    })
    url = 'https://vendor.test/start'
    page = {'text': 'Enterprise pricing annual commitment', 'title': 'Pricing',
            'requested_url': url, 'final_url': 'https://vendor.test/pricing',
            'redirect_chain': [url, 'https://vendor.test/pricing'],
            'fetched_at': '2020-01-01T00:00:00+00:00'}
    if version == 1:
        page = {key: page[key] for key in ('text', 'title')}
    queries = {
        'site:vendor.test Vendor plans pricing': [{'url': url, 'title': 'Pricing'}],
        'site:vendor.test Vendor features product': [{'url': url, 'title': 'Features'}],
        'site:other.test Other plans pricing': [{'url': 'https://other.test/pricing'}],
    }
    path = tmp_path / 'sources.json'
    path.write_text(json.dumps({
        'schema_version': version, 'request': request.model_dump(), 'queries': queries,
        'pages': {url: page}, 'search_calls': 3, 'collected_at': '2026-11-30T00:00:00+00:00',
    }))
    return SnapshotSearch(path), url


def test_snapshot_preserves_original_metadata_and_returns_defensive_copy(tmp_path):
    search, url = snapshot_fixture(tmp_path)
    document = search.fetch_document(url)
    assert document['fetched_at'] == '2020-01-01T00:00:00+00:00'
    document['redirect_chain'].append('https://injected.test')
    assert search.fetch_metadata(url)['redirect_chain'] == [url, 'https://vendor.test/pricing']
    assert search.fetch(url) == document['text']


def test_legacy_snapshot_and_string_provider_have_unknown_time(tmp_path):
    from marketlens.source_policy import fetch_source_document

    search, url = snapshot_fixture(tmp_path, version=1)
    assert fetch_source_document(search, url)['fetched_at'] is None
    legacy = SimpleNamespace(fetch=lambda requested: 'Legacy text', collected_at='2026-11-30')
    assert fetch_source_document(legacy, url)['fetched_at'] is None


def test_snapshot_dynamic_queries_keep_company_and_criterion_scope(tmp_path):
    search, url = snapshot_fixture(tmp_path)
    expected = search.search('site:vendor.test Vendor plans pricing')
    assert search.search('site:vendor.test Vendor enterprise brief annual commitment pricing') == expected
    assert search.search('uncollected query') == []
    assert search.search('site:unknown.test Vendor enterprise pricing') == []
    assert search.search('site:vendor.test Vendor brief customers') == []
    assert search.search('site:vendor.test site:other.test pricing') == []
    assert search.search('site:other.test Other pricing') == []
    assert all(item['url'] in search.pages for item in search.search('site:vendor.test enterprise pricing'))
    assert set(search.pages) == {url}


def test_snapshot_dynamic_queries_rerank_only_stored_criterion_candidates(tmp_path):
    search, url = snapshot_fixture(tmp_path)
    second = 'https://vendor.test/small'
    search.pages[second] = {**search.pages[url], 'text': 'Startup monthly pricing'}
    search.queries['site:vendor.test Vendor plans pricing'].append({'url': second, 'title': 'Startup monthly'})
    results = search.search('site:vendor.test Vendor startup monthly pricing')
    assert [item['url'] for item in results] == [second, url]


def test_table_chunks_retain_plan_price_headers_and_heading_ancestry():
    from marketlens.retrieval import chunk_document

    text = ('# Pricing\n\n## Annual commitment\n\n'
            '| Plan | Price per seat monthly |\n| --- | --- |\n'
            '| Team | USD 10 |\n| Enterprise | Contact sales |')
    chunks = chunk_document('Vendor', 'https://vendor.test/pricing', 'Pricing', text, None)
    assert len(chunks) == 2
    for item in chunks:
        assert '# Pricing\n## Annual commitment' in item.text
        assert '| Plan | Price per seat monthly |' in item.text
    assert '| Team | USD 10 |' in chunks[0].text
    assert '| Enterprise | Contact sales |' in chunks[1].text


def test_long_table_row_and_prose_keep_context_on_every_split():
    from marketlens.retrieval import chunk_document

    text = '# Product\n\n' + 'feature ' * 450
    chunks = chunk_document('Vendor', 'https://vendor.test/product', 'Product', text, None)
    assert len(chunks) >= 3
    assert all(item.text.startswith('# Product\n\n') for item in chunks)
    text = '# Plans\n\n| Plan | Conditions |\n| --- | --- |\n| Enterprise | ' + 'condition ' * 450 + '|'
    chunks = chunk_document('Vendor', 'https://vendor.test/plans', 'Plans', text, None)
    assert len(chunks) >= 3
    assert all('| Plan | Conditions |' in item.text for item in chunks)


def test_plain_paragraph_evidence_ids_stay_compatible():
    import hashlib

    from marketlens.retrieval import chunk_document

    text = 'SYNTHETIC FIXTURE: Vendor pricing example for pipeline testing.'
    url = 'https://vendor.test/page'
    evidence = chunk_document('Vendor', url, 'Title', text, None)
    assert evidence[0].text == text
    assert evidence[0].id == hashlib.sha256(('Vendor' + url + text).encode()).hexdigest()[:16]


def test_chunk_source_document_cites_final_url_and_original_time():
    from marketlens.retrieval import chunk_source_document
    from marketlens.source_policy import source_document

    url = 'https://vendor.test/start'
    document = source_document({
        'text': 'Annual pricing', 'requested_url': url, 'final_url': 'https://vendor.test/pricing',
        'redirect_chain': [url, 'https://vendor.test/pricing'],
        'fetched_at': '2020-01-01T00:00:00+00:00',
    }, url)
    evidence = chunk_source_document('Vendor', document)[0]
    assert evidence.url == document['final_url']
    assert evidence.fetched_at == document['fetched_at']
    assert evidence.content_hash == document['content_hash']
    assert evidence.source_id == document['source_id']
    assert evidence.requested_url == url
    assert evidence.redirect_chain == document['redirect_chain']


def test_qwen_revision_is_forwarded_to_both_loaders():
    from unittest.mock import Mock

    from marketlens.providers import QwenModel

    model = SimpleNamespace(config=SimpleNamespace(_commit_hash='resolved-sha'))
    model.to = lambda device: model
    tokenizer_loader = Mock(return_value=SimpleNamespace())
    model_loader = Mock(return_value=model)
    with patch.dict('sys.modules', {
        'torch': SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True), float16='float16'),
        'transformers': SimpleNamespace(
            AutoTokenizer=SimpleNamespace(from_pretrained=tokenizer_loader),
            AutoModelForCausalLM=SimpleNamespace(from_pretrained=model_loader)),
    }):
        loaded = QwenModel('model/name', revision='pinned-sha')
    assert tokenizer_loader.call_args.kwargs['revision'] == 'pinned-sha'
    assert model_loader.call_args.kwargs['revision'] == 'pinned-sha'
    assert loaded.model_revision == 'resolved-sha'


def test_collection_rechecks_cached_final_url_for_each_criterion(tmp_path):
    class Search:
        calls = 0

        def search(self, query):
            return [{'url': 'https://vendor.test/start', 'title': 'Templates'}]

        def fetch_document(self, url):
            return {'text': 'Vendor team templates', 'final_url': 'https://vendor.test/templates/team',
                    'fetched_at': '2020-01-01T00:00:00+00:00'}

    request = ResearchRequest.model_validate({
        'companies': [{'name': 'Vendor', 'website': 'https://vendor.test'},
                      {'name': 'Other', 'website': 'https://other.test'}],
    })
    data = collect_sources(request, tmp_path, search=Search())
    assert data['schema_version'] == 2
    page = data['pages']['https://vendor.test/start']
    assert page['fetched_at'] == '2020-01-01T00:00:00+00:00'
    assert page['content_hash'] and page['source_id']
    vendor_queries = {query.split()[-1]: items for query, items in data['queries'].items()
                      if query.startswith('site:vendor.test ')}
    assert vendor_queries['product']
    assert vendor_queries['positioning'] == []
    assert any(item.get('final_url') == page['final_url'] for item in data['excluded_sources'])


def test_live_extraction_preserves_html_heading_and_table_context():
    trafilatura = pytest.importorskip('trafilatura')
    from marketlens.retrieval import chunk_source_document

    url = 'https://vendor.test/pricing'
    html = ('<html><body><article><h1>Pricing</h1><p>'
            + 'Our service supports teams with annual plan pricing. ' * 25
            + '</p><h2>Annual plans</h2><table><thead><tr><th>Plan</th>'
            '<th>Monthly USD per seat</th></tr></thead><tbody><tr><td>Team</td><td>10</td>'
            '</tr><tr><td>Enterprise</td><td>Contact sales</td></tr></tbody></table>'
            '</article></body></html>')
    with web({url: (200, html)}, extract=trafilatura.extract):
        document = provider().fetch_document(url)
    chunks = chunk_source_document('Vendor', document)
    table_chunks = [item for item in chunks if '| Team |' in item.text or '| Enterprise |' in item.text]
    assert len(table_chunks) == 2
    for item in table_chunks:
        assert '# Pricing\n## Annual plans' in item.text
        assert '| Plan | Monthly USD per seat |' in item.text


def test_tokenized_table_splits_repeat_context():
    from marketlens.retrieval import chunk_document

    tokenizer = SimpleNamespace(encode=lambda text, **kwargs: text.split(), decode=lambda ids: ' '.join(ids))
    text = '# Plans\n\n| Plan | Terms |\n| --- | --- |\n| Enterprise | ' + 'condition ' * 800 + '|'
    chunks = chunk_document('Vendor', 'https://vendor.test/plans', 'Plans', text, None, tokenizer)
    assert len(chunks) >= 3
    assert all(item.text.startswith('# Plans\n| Plan | Terms |') for item in chunks)
    assert all(len(item.text.split()) <= 350 for item in chunks)
