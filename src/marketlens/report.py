from collections import Counter

from .models import AXES, Claim


def report_summary(bundle):
    kinds = dict(Counter(claim.kind for claim in bundle.claims))
    retained = sum(claim.kind != 'unknown' for claim in bundle.claims)
    covered = {(claim.company, claim.criterion) for claim in bundle.claims if claim.kind != 'unknown'}
    from .synthesis import research_gaps
    gaps = research_gaps(bundle.request, bundle.claims) if bundle.schema_version >= 2 else []
    return {'complete_cells': len(bundle.request.companies) * len(AXES) - len(gaps) if bundle.schema_version >= 2 else len(covered),
            'gap_count': len(gaps), 'records': len(bundle.claims), 'retained': retained,
            'unknown': len(bundle.claims) - retained, 'claim_kinds': kinds,
            'covered_cells': len(covered), 'total_cells': len(bundle.request.companies) * len(AXES)}


def verify(claim, evidence):
    selected = [e for e in evidence if e.id in claim.evidence_ids]
    valid = (claim.kind != "unknown" and bool(claim.evidence_ids) and bool(claim.quote.strip())
             and set(claim.evidence_ids) == {e.id for e in selected}
             and all(e.company == claim.company for e in selected)
             and all(claim.quote in e.text for e in selected))
    if valid:
        return claim, True
    return Claim(company=claim.company, criterion=claim.criterion,
                 text="Insufficient verified evidence", kind="unknown"), False


def render(bundle):
    def escape(text):
        return text.replace("|", r"\|").replace("\n", " ")
    sources = {e.id: e for e in bundle.evidence}
    numbering = {eid: i + 1 for i, eid in enumerate(dict.fromkeys(
        eid for claim in bundle.claims for eid in claim.evidence_ids if eid in sources))}
    lines = ["# MarketLens comparison", "", f"Evidence coverage: **{bundle.status}**", "",
             "Evidence reflects collection time, not guaranteed current availability.", "",
             "## Comparison", "", "| Criterion | " + " | ".join(escape(c.name) for c in bundle.request.companies) + " |",
             "|---|" + "---|" * len(bundle.request.companies)]
    for axis in AXES:
        cells = []
        for company in bundle.request.companies:
            claims = [c for c in bundle.claims if c.company == company.name and c.criterion == axis]
            cells.append("; ".join(escape(c.text) + (" [inference]" if c.kind == "inference" else "") +
                         " " + " ".join(f"[{numbering[i]}]({sources[i].url})" for i in c.evidence_ids if i in numbering) for c in claims)
                         or "Insufficient evidence")
        lines.append("| " + axis + " | " + " | ".join(cells) + " |")
    if bundle.synthesis:
        accepted = {c.id: c for c in bundle.claims if c.id and c.kind == "fact"
                    and verify(c, bundle.evidence)[1]}
        lines.extend(["", "## Comparative synthesis", "", "Research brief: " + escape(bundle.request.brief), ""])
        for point in bundle.synthesis.comparisons:
            if not all(i in accepted for i in point.claim_ids):
                continue  # An audit may have withheld a claim after synthesis was created.
            citations = list(dict.fromkeys(eid for i in point.claim_ids for eid in accepted[i].evidence_ids))
            label = "Reviewed comparison" if point.kind == "comparison" else "Evidence summary"
            links = " ".join(f"[{numbering[i]}]({sources[i].url})" for i in citations if i in numbering)
            lines.append(f"- **{point.criterion} — {label}:** {escape(point.text)} {links}")
        lines.extend(["", *["- " + escape(item) for item in bundle.synthesis.limitations], ""])
    if bundle.schema_version >= 2:
        from .synthesis import research_gaps
        gaps = research_gaps(bundle.request, bundle.claims)
        lines.extend(["", "## Unresolved gaps", ""])
        lines.extend([f"- {escape(g.company)} / {g.criterion}: {', '.join(g.missing)}" for g in gaps]
                     or ["No unresolved criterion gaps under the stated coverage checks."])
    lines.extend(["", "## Evidence", ""])
    used = {i for c in bundle.claims for i in c.evidence_ids}
    for e in bundle.evidence:
        if e.id in used:
            lines.extend([f"### [{numbering[e.id]}] {e.title}",
                          f"Source: {e.url} · Collected: {e.fetched_at or 'unknown (legacy source)'}", "", "> " + e.text.replace("\n", "\n> "), ""])
    if bundle.assessments:
        lines.extend(["## Model assessments", "", "Model-assisted assessment; independent human review pending.", ""])
        for assessment in bundle.assessments:
            lines.append("- " + escape(f"{assessment.get('company', '')} / {assessment.get('criterion', '')}: "
                                      f"{assessment.get('verdict', '')} — {assessment.get('reason', '')}"))
        lines.append("")
    lines.extend(["## Limitations", ""] + ["- " + x for x in bundle.warnings])
    return "\n".join(lines) + "\n"
