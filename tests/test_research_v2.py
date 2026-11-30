"""Behavioral regressions for research v2 and v1 report compatibility."""

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from marketlens.demo import DemoModel, DemoSearch
from marketlens.models import (
    AXES,
    Claim,
    Company,
    ComparisonAssessment,
    ComparisonDraft,
    PricingDetails,
    ReportBundle,
    ResearchRequest,
    Settings,
)
from marketlens.pipeline import run_research
from marketlens.report import render, report_summary
from marketlens.retrieval import chunk_document
from marketlens.synthesis import claim_id, research_gaps, synthesize


def request():
    return ResearchRequest(companies=[Company(name="Notion", website="https://www.notion.com"),
                                      Company(name="Asana", website="https://asana.com")],
                           brief="Compare collaboration for a small engineering team")


def run(output, search=None, model=None, **settings):
    return run_research(request(), Settings(retrieval="bm25", **settings), output,
                        search or DemoSearch(), model or DemoModel(), graph=False)


class UnitlessSearch(DemoSearch):
    def fetch(self, url):
        if url.endswith("/pricing"):
            name = url.split("/")[-2]
            return f"{name} pricing Example plan costs USD 10 per month."
        return super().fetch(url)


def test_partial_pricing_triggers_targeted_followup_then_stops_without_evidence():
    class Search(UnitlessSearch):
        def __init__(self):
            self.queries_seen = []

        def search(self, query):
            self.queries_seen.append(query)
            return super().search(query)

    with tempfile.TemporaryDirectory() as output:
        search = Search()
        bundle = run(output, search, rounds=2)
        assert bundle.schema_version == 2
        assert bundle.status == "partial"
        assert {g.criterion for g in bundle.gaps} == {"pricing"}
        assert all("unit" in g.missing for g in bundle.gaps)
        assert bundle.manifest["stop_reason"] == "no_new_evidence_after_followup"
        assert search.calls == 12  # Ten initial cells plus two pricing follow-ups.
        assert all(request().brief in q for q in search.queries_seen)
        assert all("unit" in q for q in search.queries_seen[-2:])
        assert report_summary(bundle)["complete_cells"] == 8
        assert report_summary(bundle)["covered_cells"] == 10
        traces = [json.loads(line) for line in Path(output, "traces.jsonl").read_text().splitlines()]
        assert {"reviewer", "supervisor", "researcher", "synthesis"} <= {t["node"] for t in traces}
        assert bundle.assessments


def test_empty_followup_does_not_discard_accepted_claims():
    class Model(DemoModel):
        def __init__(self):
            self.seen = set()

        def analyze(self, company, criterion, evidence, brief=""):
            key = company, criterion
            if key in self.seen:
                return []
            self.seen.add(key)
            return super().analyze(company, criterion, evidence, brief)

    with tempfile.TemporaryDirectory() as output:
        bundle = run(output, UnitlessSearch(), Model(), rounds=2)
        assert len(bundle.claims) == 10
        assert all(c.kind == "fact" and c.id for c in bundle.claims)
        assert len(bundle.assessments) == 10


def test_optional_metadata_preserves_final_url_timestamp_and_provenance():
    class Search(DemoSearch):
        refresh_sources = False

        def fetch_document(self, url):
            final = url.replace("/__synthetic__/", "/canonical/")
            return {"requested_url": url, "final_url": final, "redirect_chain": [url, final],
                    "text": super().fetch(url), "fetched_at": "2025-01-02T03:04:05+00:00"}

    with tempfile.TemporaryDirectory() as output:
        search = Search()
        bundle = run(output, search, rounds=0, refresh_sources=True)
        assert bundle.status == "complete"
        assert search.refresh_sources
        assert len(bundle.evidence) == 10
        for e in bundle.evidence:
            assert "/canonical/" in e.url
            assert e.fetched_at == "2025-01-02T03:04:05+00:00"
            assert e.requested_url in e.redirect_chain
            assert e.redirect_chain[-1] == e.url
            assert e.source_id


def test_final_url_is_checked_before_evidence_admission():
    class Search(DemoSearch):
        def fetch_document(self, url):
            final = "https://unrelated.example/pricing"
            return {"text": super().fetch(url), "requested_url": url, "final_url": final,
                    "fetched_at": "2025-01-02T03:04:05+00:00", "redirect_chain": [url, final]}

    with tempfile.TemporaryDirectory() as output:
        bundle = run(output, Search(), rounds=0)
        assert not bundle.evidence
        assert all(c.kind == "unknown" for c in bundle.claims)
        assert any("redirected" in warning for warning in bundle.warnings)


def test_legacy_string_fetch_has_unknown_timestamp_and_v1_reports_render():
    with tempfile.TemporaryDirectory() as output:
        bundle = run(output, rounds=0)
        assert all(e.fetched_at is None for e in bundle.evidence)
        legacy = bundle.model_dump(exclude={"synthesis", "gaps", "assessments"})
        legacy["schema_version"] = 1
        for claim in legacy["claims"]:
            claim.pop("id")
            claim.pop("pricing")
        for evidence in legacy["evidence"]:
            for field in ("source_id", "requested_url", "redirect_chain"):
                evidence.pop(field)
        viewed = ReportBundle.model_validate(legacy)
        text = render(viewed)
        assert "## Comparison" in text
        assert "unknown (legacy source)" in text
        assert viewed.synthesis is None
        assert not viewed.gaps


def test_runtime_revisions_and_research_version_protect_resume():
    with tempfile.TemporaryDirectory() as output:
        first = DemoModel()
        first.model_revision = "revision-a"
        bundle = run(output, model=first, rounds=0)
        assert bundle.manifest["model_revision"] == "revision-a"
        assert bundle.manifest["embedding_revision"] == "unknown"
        second = DemoModel()
        second.model_revision = "revision-b"
        with pytest.raises(ValueError, match="different request or configuration"):
            run(output, model=second, rounds=0)


def test_inference_cannot_close_factual_gaps_and_pricing_conditions_cannot_be_pooled():
    req = request()
    common = dict(company="Notion", criterion="pricing", evidence_ids=["e"])
    first = Claim(**common, text="Example plan USD 10", quote="Example plan USD 10")
    second = Claim(**common, text="per seat per month", quote="per seat per month")
    gaps = research_gaps(req, [first, second])
    pricing = next(g for g in gaps if g.company == "Notion" and g.criterion == "pricing")
    assert {"unit", "cadence", "plan", "amount_currency"} <= set(pricing.missing)
    inference = first.model_copy(update={"criterion": "product", "kind": "inference"})
    assert any(g.company == "Notion" and g.criterion == "product" for g in research_gaps(req, [inference]))


def test_normalized_pricing_and_annual_commitment_must_be_supported():
    text = "Example plan USD 10 per seat per month, billed annually"
    fact = Claim(company="Notion", criterion="pricing", text=text, quote=text, evidence_ids=["e"],
                 pricing=PricingDetails(plan="Example", amount="10", currency="USD", unit="seat", cadence="monthly"))
    assert not any(g.company == "Notion" and g.criterion == "pricing" for g in research_gaps(request(), [fact]))
    bad = fact.model_copy(update={"text": text.removesuffix(", billed annually"),
                                 "pricing": fact.pricing.model_copy(update={"currency": "EUR"})})
    gap = next(g for g in research_gaps(request(), [bad]) if g.company == "Notion" and g.criterion == "pricing")
    assert {"billing_commitment", "pricing.currency"} <= set(gap.missing)


def synthesis_fixture():
    claims, evidence = [], []
    for company in request().companies:
        for axis in AXES:
            text = f"{company.name} {axis} factual fixture"
            chunk = chunk_document(company.name, company.website + "/" + axis, axis, text, None)[0]
            evidence.append(chunk)
            claim = Claim(company=company.name, criterion=axis, text=text, quote=text, evidence_ids=[chunk.id])
            claim.id = claim_id(claim)
            claims.append(claim)
    return claims, evidence


@pytest.mark.parametrize("verdict", ["unsupported", "uncertain", "missing", "malformed"])
def test_unsupported_cross_company_synthesis_is_withheld(verdict):
    claims, evidence = synthesis_fixture()
    fabricated = "Notion automates deployment while Asana lacks deployment automation."

    def structured(instruction, payload, schema):
        if schema is ComparisonDraft:
            if payload['criterion'] != 'product':
                return ComparisonDraft()
            return ComparisonDraft(text=fabricated, claim_ids=['F1', 'F2'])
        assert schema is ComparisonAssessment
        if verdict == 'missing':
            return {}
        if verdict == 'malformed':
            return [{'verdict': 'supported', 'reason': 'Wrong shape'}]
        return ComparisonAssessment(verdict=verdict, reason='The sources do not establish this difference')

    result = synthesize(request(), claims, [], SimpleNamespace(structured=structured), evidence)
    assert fabricated not in " ".join(p.text for p in result.comparisons)
    assert all(p.kind == "evidence_summary" for p in result.comparisons)
    assert result.assessments


def test_comparisons_are_generated_and_reviewed_one_criterion_at_a_time():
    claims, evidence = synthesis_fixture()
    generated, reviewed = [], []

    def structured(instruction, payload, schema):
        assert len(payload['facts']) <= 4
        if schema is ComparisonDraft:
            generated.append(payload['criterion'])
            return ComparisonDraft(text=f"Both companies provide {payload['criterion']} fixture information.",
                                   claim_ids=['F1', 'F2'])
        assert schema is ComparisonAssessment
        reviewed.append(payload['criterion'])
        assert len(payload['contexts']) <= 4
        return ComparisonAssessment(verdict='supported', reason='Fixture review')

    result = synthesize(request(), claims, [], SimpleNamespace(structured=structured), evidence)
    assert generated == reviewed == AXES
    assert all(p.kind == "comparison" for p in result.comparisons)
    assert all(set(p.claim_ids) <= {c.id for c in claims} for p in result.comparisons)


def test_invented_claim_ids_never_reach_synthesis_review():
    claims, evidence = synthesis_fixture()

    def structured(instruction, payload, schema):
        assert schema is ComparisonDraft
        return ComparisonDraft(text='Unsupported superiority', claim_ids=['F1', 'invented'])

    result = synthesize(request(), claims, [], SimpleNamespace(structured=structured), evidence)
    assert all(p.kind == "evidence_summary" for p in result.comparisons)
    assert result.assessments[0]["verdict"] == "withheld"


def test_failed_axis_does_not_abort_other_comparisons():
    claims, evidence = synthesis_fixture()

    def structured(instruction, payload, schema):
        if schema is ComparisonDraft:
            if payload['criterion'] == 'product':
                raise RuntimeError('one failed criterion')
            return ComparisonDraft(text='Both companies have documented offerings.', claim_ids=['F1','F2'])
        return ComparisonAssessment(verdict='supported', reason='fixture')

    result = synthesize(request(), claims, [], SimpleNamespace(structured=structured), evidence)
    assert len([p for p in result.comparisons if p.kind == 'comparison']) == 4
    assert any(p.criterion == 'product' and p.kind == 'evidence_summary' for p in result.comparisons)


def test_search_budget_stays_bounded_even_for_provider_without_counter():
    legacy = SimpleNamespace(search=lambda query: [], fetch=lambda url: "")
    with tempfile.TemporaryDirectory() as output:
        bundle = run(output, legacy, rounds=2, max_searches=3)
        assert bundle.manifest["search_calls_total"] == 3
        assert bundle.manifest["stop_reason"] == "search_budget_exhausted"


def test_conflicting_structured_prices_leave_gap():
    claims = []
    for amount in ['10', '20']:
        text = f'Example plan costs USD {amount} per seat per month.'
        claims.append(Claim(company='Notion', criterion='pricing', text=text, quote=text,
                            evidence_ids=['e'], pricing=PricingDetails(plan='Example',
                            amount=amount, currency='USD', unit='per seat', cadence='per month')))
    gaps = research_gaps(request(), claims)
    assert any('conflicting prices' in item for gap in gaps for item in gap.missing)


def test_embedding_cache_survives_encoder_restart_and_separates_revisions(tmp_path):
    import numpy as np

    from marketlens.retrieval import CachedEncoder
    from marketlens.storage import Cache

    class Encoder:
        calls = 0

        def encode(self, texts, **kwargs):
            self.calls += 1
            return np.asarray([[1.0, 0.0] for _ in texts])

    db = Cache(tmp_path / 'cache.sqlite')
    encoder = Encoder()
    CachedEncoder(encoder, db, 'revision-a').encode(['passage: one'])
    assert encoder.calls == 1
    CachedEncoder(encoder, db, 'revision-a').encode(['passage: one'])
    assert encoder.calls == 1
    CachedEncoder(encoder, db, 'revision-b').encode(['passage: one'])
    assert encoder.calls == 2
    db.close()


def test_progress_events_show_each_stage_without_source_content(tmp_path):
    events = []
    bundle = run_research(request(), Settings(retrieval='bm25', rounds=0), tmp_path,
                          DemoSearch(), DemoModel(), on_event=events.append)
    stages = [item['stage'] for item in events]
    assert stages[0] == 'loading'
    assert stages[-1] == 'complete'
    assert {'ready', 'research', 'review', 'synthesis', 'supervisor'} <= set(stages)
    assert sum(stage == 'research' for stage in stages) == 10
    assert events[-1]['status'] == bundle.status
    assert all('text' not in event and 'quote' not in event for event in events)
