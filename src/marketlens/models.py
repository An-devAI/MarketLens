from typing import ClassVar, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, Field, field_validator, model_validator

Criterion = Literal["product", "pricing", "customers", "integrations", "positioning"]

AXES: list[Criterion] = ["product", "pricing", "customers", "integrations", "positioning"]
CRITERION_REQUIREMENTS = {
    "product": "A concrete capability or use case of the company offering",
    "pricing": "A named plan, amount and currency, billing unit, and billing cadence; retain annual commitment conditions",
    "customers": "An identified customer or explicitly stated target customer segment",
    "integrations": "An identified supported external service or explicit API integration capability",
    "positioning": "A company-specific stated value proposition, not generic buying advice",
}

RETRIEVAL_QUERIES = {
    "product": "product features capabilities use cases tools",
    "pricing": "pricing plans price monthly annually billed per seat USD currency",
    "customers": "customers customer stories clients startups enterprise teams",
    "integrations": "integrations connects applications API Slack Salesforce",
    "positioning": "positioning mission differentiated unique value proposition platform",
}


SEARCH_TERMS = {
    "product": "product features overview -inurl:jobs -inurl:careers -inurl:templates",
    "pricing": "pricing plans monthly annually per seat",
    "customers": "customer stories case studies customers -inurl:jobs -inurl:careers",
    "integrations": "integrations apps connections supported tools",
    "positioning": "about company mission platform -inurl:jobs -inurl:careers -inurl:blog -inurl:developers",
}


def build_search_query(company, criterion):
    domain = urlsplit(company.website).hostname
    return f"site:{domain} {company.name} {SEARCH_TERMS[criterion]} {criterion}"


class Company(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    website: str

    @field_validator("website")
    @classmethod
    def website_valid(cls, value):
        parsed = urlsplit(value)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username:
            raise ValueError("Provide a public HTTPS company website")
        return value


class ResearchRequest(BaseModel):
    companies: list[Company] = Field(min_length=2, max_length=3)
    brief: str = Field(default="Compare these companies using public evidence", max_length=2000)

    @model_validator(mode="after")
    def unique_names(self):
        if len({c.name.casefold() for c in self.companies}) != len(self.companies):
            raise ValueError("Company names must be unique")
        return self


class Evidence(BaseModel):
    id: str
    company: str
    url: str
    title: str
    text: str
    fetched_at: str | None
    content_hash: str
    published_at: str | None = None
    source_id: str | None = None
    requested_url: str | None = None
    redirect_chain: list[str] = Field(default_factory=list)


class PricingDetails(BaseModel):
    plan: str
    amount: str
    currency: str
    unit: str
    cadence: str


class Claim(BaseModel):
    id: str = ""
    pricing: PricingDetails | None = None
    company: str
    criterion: Literal["product", "pricing", "customers", "integrations", "positioning"]
    text: str = Field(min_length=1)
    evidence_ids: list[str] = Field(default_factory=list)
    quote: str = ""
    kind: Literal["fact", "inference", "unknown"] = "fact"


class ClaimBatch(BaseModel):
    claims: list[Claim] = Field(max_length=2)


class ResearchPlan(BaseModel):
    queries: list[str] = Field(min_length=1, max_length=3)


class Settings(BaseModel):
    max_searches: int = Field(default=30, ge=1, le=30)
    max_documents: int = Field(default=30, ge=1, le=30)
    rounds: int = Field(default=2, ge=0, le=2)
    semantic_review: bool = True
    refresh_sources: bool = False
    retrieval: Literal["bm25", "dense", "hybrid"] = "hybrid"
    model: str = "Qwen/Qwen3-4B-Instruct-2507"
    embedding: str = "intfloat/multilingual-e5-small"
    model_revision: str | None = None
    embedding_revision: str | None = None


class ReportBundle(BaseModel):
    schema_version: Literal[1, 2] = 1
    gaps: list["ResearchGap"] = Field(default_factory=list)
    assessments: list[dict] = Field(default_factory=list)
    synthesis: "SynthesisResult | None" = None
    request: ResearchRequest
    claims: list[Claim]
    evidence: list[Evidence]
    warnings: list[str]
    manifest: dict
    status: Literal["complete", "partial"]


class ClaimAssessment(BaseModel):
    record: int = Field(ge=0)
    verdict: Literal['supported', 'unsupported', 'uncertain']
    reason: str = Field(min_length=1, max_length=1200)


class AssessmentBatch(BaseModel):
    assessments: list[ClaimAssessment] = Field(max_length=2)


class ResearchGap(BaseModel):
    company: str
    criterion: Literal["product", "pricing", "customers", "integrations", "positioning"]
    missing: list[str]


class SynthesisPoint(BaseModel):
    kind: Literal["comparison", "evidence_summary"] = "evidence_summary"
    criterion: Literal["product", "pricing", "customers", "integrations", "positioning"]
    text: str = ""
    claim_ids: list[str] = Field(min_length=1, max_length=6)


class SynthesisResult(BaseModel):
    comparisons: list[SynthesisPoint] = Field(default_factory=list, max_length=5)
    limitations: list[str] = Field(default_factory=list)
    assessments: list[dict] = Field(default_factory=list)


ReportBundle.model_rebuild()


class ComparisonDraft(BaseModel):
    generation_tokens: ClassVar[int] = 384
    context_tokens: ClassVar[int] = 4096
    text: str = Field(default="", max_length=600)
    claim_ids: list[str] = Field(default_factory=list, max_length=4)


class ComparisonAssessment(BaseModel):
    generation_tokens: ClassVar[int] = 192
    context_tokens: ClassVar[int] = 4096
    verdict: Literal["supported", "unsupported", "uncertain"]
    reason: str = Field(min_length=1, max_length=600)
