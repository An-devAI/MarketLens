"""Collect bounded public sources locally for reproducible remote inference."""

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

from .models import AXES, ResearchRequest, Settings, build_search_query
from .source_policy import (
    POLICY_VERSION,
    SourceDocument,
    fetch_source_document,
    source_decision,
    source_document,
)
from .storage import Cache, atomic_json


class SnapshotSearch:
    """Read a collected snapshot without credentials or outbound search calls."""

    def __init__(self, path):
        raw = Path(path).read_bytes()
        self.snapshot_hash = hashlib.sha256(raw).hexdigest()
        data = json.loads(raw)
        self.request = ResearchRequest.model_validate(data["request"])
        self.queries = data["queries"]
        self.pages = data["pages"]
        self.schema_version = data.get("schema_version", 1)
        self.collection_search_calls = data["search_calls"]
        self.calls = 0
        self.collected_at = data["collected_at"]

    def search(self, query):
        if query in self.queries:
            return self.queries[query]
        # Briefs and gap planning change query wording, not the snapshot corpus.
        def scope(value):
            domains = re.findall(r"(?:^|\s)site:([^\s]+)", value)
            words = value.split()
            if len(domains) != 1 or not words or words[-1] not in AXES:
                return None
            return domains[0].lower().rstrip('.'), words[-1]

        requested = scope(query)
        if requested is None:
            return []
        company = next((company for company in self.request.companies
                        if (urlsplit(company.website).hostname or '').lower().rstrip('.')
                        == requested[0]), None)
        if company is None:
            return []
        candidates: dict[str, dict] = {}
        for stored_query, items in self.queries.items():
            if scope(stored_query) != requested:
                continue
            for item in items:
                url = item['url']
                page = self.pages.get(url)
                if page is None or not source_decision(url, company.website, requested[1]).allowed:
                    continue
                final_url = page.get('final_url', url)
                if not source_decision(final_url, company.website, requested[1]).allowed:
                    continue
                candidates.setdefault(url, item)
        terms = set(re.findall(r"\w+", query.casefold()))

        def relevance(item):
            page = self.pages[item['url']]
            text = item.get('title', '') + ' ' + page['text']
            return len(terms.intersection(re.findall(r"\w+", text.casefold())))

        return sorted(candidates.values(), key=relevance, reverse=True)

    def fetch(self, url):
        return self.pages[url]["text"]

    def fetch_document(self, url):
        """Replay original provenance, independent of live-cache TTL.

        Legacy snapshots have unknown fetch time, never their collection time.
        """
        page = self.pages[url]
        if self.schema_version < 2:
            page = {"requested_url": url, "final_url": url,
                    "redirect_chain": [url], "fetched_at": None, **page}
        return source_document(page, url)

    def fetch_metadata(self, url):
        return self.fetch_document(url)


def collect_sources(request, output, settings=None, search=None):
    settings = settings or Settings()
    target = Path(output)
    target.mkdir(parents=True, exist_ok=True)
    cache = Cache(target / "collection.sqlite")
    fingerprint = hashlib.sha256(request.model_dump_json().encode()).hexdigest()
    identity = cache.get("request_hash")
    if identity and identity != fingerprint:
        cache.close()
        raise ValueError("Collection directory belongs to another request")
    cache.put("request_hash", fingerprint)
    try:
        if search is None:
            from .providers import TavilySearch

            search = TavilySearch(cache, settings.max_searches,
                                  refresh_sources=getattr(settings, "refresh_sources", False))
        search.calls = cache.get("search_calls") or 0
        queries: dict[str, list[dict[str, str]]] = {}
        pages: dict[str, SourceDocument] = {}
        errors: list[dict[str, str]] = []
        excluded = []
        quota = max(1, settings.max_documents // len(request.companies))
        for company in request.companies:
            selected: set[str] = set()
            for axis in AXES:
                query = build_search_query(company, axis)
                queries[query] = []
                try:
                    for item in search.search(query):
                        if len(queries[query]) >= max(1, quota // len(AXES)):
                            break
                        url = item["url"]
                        decision = source_decision(url, company.website, axis)
                        if not decision.allowed:
                            excluded.append({"url": url, "company": company.name, "criterion": axis, "reason": decision.reason})
                            continue
                        if url not in selected and len(selected) >= quota:
                            continue
                        if url not in pages and len(pages) >= settings.max_documents:
                            continue
                        try:
                            document = pages.get(url)
                            if document is None:
                                document = fetch_source_document(search, url)
                            decision = source_decision(document["final_url"], company.website, axis)
                            if not decision.allowed:
                                excluded.append({"url": url, "final_url": document["final_url"],
                                                 "company": company.name, "criterion": axis,
                                                 "reason": decision.reason})
                                continue
                            if url not in pages:
                                pages[url] = {**document, "title": item.get("title", url)}
                            selected.add(url)
                            queries[query].append({"url": url, "title": pages[url]["title"]})
                        except Exception as exc:
                            errors.append({"url": url, "error": type(exc).__name__})
                except Exception as exc:
                    errors.append({"query": query, "error": type(exc).__name__})
                finally:
                    cache.put("search_calls", search.calls)
        data = {"schema_version": 2, "request": request.model_dump(), "queries": queries,
                "pages": pages, "search_calls": search.calls, "errors": errors,
                "source_policy": POLICY_VERSION, "excluded_sources": excluded,
                "collected_at": datetime.now(timezone.utc).isoformat()}
        atomic_json(target / "sources.json", data)
        return data
    finally:
        cache.close()
