from types import SimpleNamespace

from marketlens.audit import audit_report
from marketlens.models import (
    AssessmentBatch,
    Claim,
    ClaimAssessment,
    Company,
    Evidence,
    ReportBundle,
    ResearchRequest,
    SynthesisPoint,
    SynthesisResult,
)


def test_audit_removes_synthesis_using_withheld_claim():
    request = ResearchRequest(companies=[Company(name='A', website='https://a.example'),
                                         Company(name='B', website='https://b.example')])
    evidence = Evidence(id='e', company='A', url='https://a.example/product',
                        title='Product', text='A provides projects.', fetched_at=None,
                        content_hash='hash')
    claim = Claim(id='c', company='A', criterion='product', text='A provides projects.',
                  quote='A provides projects.', evidence_ids=['e'])
    original = ReportBundle(schema_version=2, request=request, evidence=[evidence],
                            claims=[claim], warnings=[], manifest={}, status='partial',
                            synthesis=SynthesisResult(comparisons=[SynthesisPoint(
                                criterion='product', text='A provides projects.', claim_ids=['c'])]))
    assessor = SimpleNamespace(assess=lambda *args: AssessmentBatch(assessments=[
        ClaimAssessment(record=0, verdict='unsupported', reason='Not established')]))
    reviewed, _ = audit_report(original, assessor)
    assert reviewed.claims[0].kind == 'unknown'
    assert reviewed.synthesis.comparisons == []
    assert reviewed.gaps
