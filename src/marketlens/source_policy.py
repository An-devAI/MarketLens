"""Conservative source eligibility; eligibility does not establish factual truth."""

import hashlib
from dataclasses import dataclass
from datetime import datetime
from typing import NotRequired, TypedDict
from urllib.parse import unquote, urlsplit

POLICY_VERSION = 'vendor-sources-v2'


class SourceDocument(TypedDict):
    """Fetch/replay contract. Chain records known URLs, including requested and final, in order.

    Admission must check final_url against the company/criterion before chunking.
    fetched_at is the original aware ISO timestamp, or None when unknown;
    cache and replay never change it.
    """

    text: str
    final_url: str
    fetched_at: str | None
    redirect_chain: list[str]
    requested_url: str
    content_hash: str
    source_id: str
    title: NotRequired[str]


def source_document(value, requested_url) -> SourceDocument:
    """Validate and copy metadata; never manufacture provenance for stored pages."""
    if not isinstance(value, dict):
        raise ValueError('Source document metadata is required')
    for key in ('text', 'final_url', 'requested_url'):
        if not isinstance(value.get(key), str) or not value[key].strip():
            raise ValueError(f'Source document requires {key}')
    if value['requested_url'] != requested_url:
        raise ValueError('Source document requested URL mismatch')
    if 'fetched_at' not in value:
        raise ValueError('Source document requires fetched_at (None when unknown)')
    if value['fetched_at'] is not None:
        fetched = datetime.fromisoformat(value['fetched_at'])
        if fetched.tzinfo is None or fetched.utcoffset() is None:
            raise ValueError('Source document fetched_at requires a timezone')
    chain = value.get('redirect_chain')
    if (not isinstance(chain, list) or not chain
            or any(not isinstance(url, str) or not url for url in chain)
            or chain[0] != requested_url or chain[-1] != value['final_url']):
        raise ValueError('Source document requires a complete redirect chain')
    digest = hashlib.sha256(value['text'].encode()).hexdigest()
    source_id = hashlib.sha256((value['final_url'] + '\n' + digest).encode()).hexdigest()[:16]
    document: SourceDocument = {
        'text': value['text'], 'final_url': value['final_url'],
        'fetched_at': value['fetched_at'], 'redirect_chain': list(chain),
        'requested_url': requested_url, 'content_hash': digest, 'source_id': source_id,
    }
    if isinstance(value.get('title'), str):
        document['title'] = value['title']
    return document


def fetch_source_document(search, url) -> SourceDocument:
    """Adapt providers while preserving the historical fetch(url) -> str API.

    Prefer fetch_document. String-only providers may expose fetch_metadata(url)
    or a metadata dict (URL-keyed or direct). Legacy string fetches without
    metadata have unknown fetched_at (None) and assume no redirects. Providers
    must implement metadata to report redirects or reuse cached pages safely.
    """
    if callable(getattr(search, 'fetch_document', None)):
        value = search.fetch_document(url)
        if not isinstance(value, dict):
            raise ValueError('Source document metadata is required')
        final_url = value.get('final_url', url)
        return source_document({
            **value, 'requested_url': value.get('requested_url', url),
            'redirect_chain': value.get('redirect_chain', [url] if final_url == url
                                       else [url, final_url]),
        }, url)
    text = search.fetch(url)
    if isinstance(text, dict):
        return source_document(text, url)
    metadata_method = getattr(search, 'fetch_metadata', None)
    if callable(metadata_method):
        metadata = metadata_method(url)
    else:
        metadata = getattr(search, 'metadata', None)
        if isinstance(metadata, dict) and url in metadata:
            metadata = metadata[url]
    if metadata is None:
        metadata = {'fetched_at': None}
    if not isinstance(metadata, dict):
        raise ValueError('Source metadata must be a dict')
    final_url = metadata.get('final_url', url)
    return source_document({
        **metadata, 'text': text, 'requested_url': metadata.get('requested_url', url),
        'final_url': final_url,
        'redirect_chain': metadata.get('redirect_chain', [url] if final_url == url
                                       else [url, final_url]),
    }, url)


@dataclass(frozen=True)
class SourceDecision:
    allowed: bool
    category: str
    reason: str


def source_decision(url, website, criterion=None):
    source = urlsplit(url)
    vendor = urlsplit(website).hostname or ''
    vendor = vendor.lower().rstrip('.').removeprefix('www.')
    host = (source.hostname or '').lower().rstrip('.')
    if source.scheme != 'https' or source.username or not vendor:
        return SourceDecision(False, 'invalid', 'A public vendor HTTPS URL is required')
    if host != vendor and not host.endswith('.' + vendor):
        return SourceDecision(False, 'external', 'Source is outside the requested vendor domain')
    labels = host.removesuffix(vendor).strip('.').split('.')
    if any(label in {'forum', 'forums', 'community', 'discuss', 'discourse'} for label in labels):
        return SourceDecision(False, 'community', 'Community posts are not authoritative vendor statements')
    parts = set(unquote(source.path).lower().split('/'))
    if parts.intersection({'jobs', 'careers'}):
        return SourceDecision(False, 'recruiting', 'Recruiting material is outside the comparison criteria')
    if criterion == 'positioning' and 'templates' in parts:
        return SourceDecision(False, 'template', 'Customer mission templates do not establish vendor positioning')
    return SourceDecision(True, 'vendor_url', 'Vendor-domain URL; authorship, scope and freshness still need review')
