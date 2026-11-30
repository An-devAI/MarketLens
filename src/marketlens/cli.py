import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from .models import Evidence, ResearchRequest, Settings


def main():
    parser = argparse.ArgumentParser(description="Evidence-linked company research")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("research")
    run.add_argument("request", type=Path)
    run.add_argument("--sources", type=Path, help="Use a precollected snapshot without search credentials")
    run.add_argument("--output", default="outputs/latest")
    run.add_argument("--settings", type=Path, help="Research settings JSON")
    run.add_argument("--refresh-sources", action="store_true")
    run.add_argument("--demo", action="store_true", help="Synthetic offline fixture; no real research")
    collect = sub.add_parser("collect")
    collect.add_argument("request", type=Path)
    collect.add_argument("--output", default="outputs/collection")
    collect.add_argument("--settings", type=Path)
    collect.add_argument("--refresh-sources", action="store_true")
    audit = sub.add_parser("audit", help="Model-assisted review of a fixed report; requires CUDA")
    audit.add_argument("report", type=Path)
    audit.add_argument("--output", type=Path, default=Path("outputs/audit"))
    view = sub.add_parser("view")
    view.add_argument("bundle", type=Path)
    bench = sub.add_parser("evaluate")
    bench.add_argument("corpus", type=Path)
    bench.add_argument("questions", type=Path)
    bench.add_argument("--all-modes", action="store_true")
    bench.add_argument("--split", default="test", choices=["dev", "test"])
    bench.add_argument("--output", default="outputs/metrics.json")
    serve_parser = sub.add_parser("serve", help="Open local research app or read-only public demo")
    serve_parser.add_argument("--mode", choices=["local", "demo"], default="local")
    serve_parser.add_argument("--runner", choices=["kaggle", "fixture"], default="kaggle")
    worker = sub.add_parser("worker", help="Process the durable local job queue")
    worker.add_argument("--runner", choices=["kaggle", "fixture"], default="kaggle")
    review = sub.add_parser("review", help="Export frozen private human-review scaffold")
    review.add_argument("reports", nargs="+", type=Path)
    review.add_argument("--output", type=Path, default=Path("outputs/review"))
    review.add_argument("--dev-count", type=int, default=20)
    review.add_argument("--test-count", type=int, default=30)
    review_metrics = sub.add_parser("review-metrics", help="Measure completed human judgments")
    review_metrics.add_argument("review", type=Path)
    args = parser.parse_args()
    settings = Settings()
    if args.command in ("research", "collect"):
        if args.settings:
            settings = Settings.model_validate_json(args.settings.read_text())
        if args.refresh_sources:
            settings = settings.model_copy(update={"refresh_sources": True})
    if args.command == "review":
        from .review import export_review
        export_review(args.reports, args.output, dev_count=args.dev_count, test_count=args.test_count)
        print(str(args.output))
    elif args.command == "review-metrics":
        from .review import evaluate_review, load_review
        print(json.dumps(evaluate_review(load_review(args.review)), indent=2))
    elif args.command == "serve":
        from .web import serve
        serve(args.mode, args.runner)
    elif args.command == "worker":
        from .worker import main as worker_main
        worker_main(args.runner)
    elif args.command == "audit":
        from .audit import audit_report
        from .models import ReportBundle
        from .providers import QwenModel
        from .report import render, report_summary
        from .storage import atomic_json
        original = ReportBundle.model_validate_json(args.report.read_text())
        bundle, decisions = audit_report(original, QwenModel(Settings().model))
        args.output.mkdir(parents=True, exist_ok=True)
        atomic_json(args.output / "report.json", bundle.model_dump())
        atomic_json(args.output / "assessments.json", decisions)
        (args.output / "report.md").write_text(render(bundle))
        print(json.dumps(dict(report_summary(bundle), status=bundle.status)))
    elif args.command == "collect":
        from .collection import collect_sources
        request = ResearchRequest.model_validate_json(args.request.read_text())
        data = collect_sources(request, args.output, settings=settings)
        print(json.dumps({"pages": len(data["pages"]), "search_calls": data["search_calls"], "errors": len(data["errors"])}))
    elif args.command == "research":
        from .pipeline import run_research
        request = ResearchRequest.model_validate_json(args.request.read_text())
        if args.demo:
            from .demo import DemoModel, DemoSearch
            bundle = run_research(request, Settings(retrieval="bm25", rounds=0), args.output,
                                  DemoSearch(), DemoModel(), graph=False)
        elif args.sources:
            from .collection import SnapshotSearch
            search = SnapshotSearch(args.sources)
            if search.request != request:
                parser.error("Source snapshot belongs to another research request")
            bundle = run_research(request, settings=settings, output=args.output, search=search)
        else:
            bundle = run_research(request, settings=settings, output=args.output)
        from .report import report_summary
        print(json.dumps(dict(report_summary(bundle), status=bundle.status, output=args.output, warnings=bundle.warnings), indent=2))
    elif args.command == "evaluate":
        from .evaluation import evaluate
        evidence = [Evidence.model_validate_json(line) for line in args.corpus.read_text().splitlines() if line]
        questions = [json.loads(line) for line in args.questions.read_text().splitlines() if line]
        encoder = None
        if args.all_modes:
            os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
            from sentence_transformers import SentenceTransformer
            encoder = SentenceTransformer(Settings().embedding, device="cpu", token=False)
        result = evaluate(evidence, questions, ("bm25", "dense", "hybrid") if args.all_modes else ("bm25",), encoder, args.split)
        target = Path(args.output)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2))
    else:
        subprocess.run([sys.executable, "-m", "streamlit", "run", str(Path(__file__).with_name("viewer.py")), "--", str(args.bundle)], check=True)


if __name__ == "__main__":
    main()
