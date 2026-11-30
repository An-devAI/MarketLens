# MarketLens

Evidence-linked company research and comparison. Enter 2–3 companies and a brief to compare products, pricing, customers, integrations and positioning. Inspect cited excerpts, review findings, and download English Markdown/JSON reports.

## Demo

[Open public demo](https://marketlens-evidence-demo.steelymarmot2.chatgpt.site) · [Sample comparison](examples/reports/saas-sample.md) · [Walkthrough](docs/demo/walkthrough.mp4) · [Captions](docs/demo/walkthrough.srt)

![MarketLens comparison viewer](docs/demo/comparison.png)

The saved sample uses curated company-page excerpts. The walkthrough shows four viewer screens. Synthetic demo runs demonstrate application behavior. These artifacts are not quality measurements or unedited live model reports; independent human evidence is pending.

## Start locally

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/An-devAI/MarketLens.git
cd MarketLens
uv sync --frozen --extra viewer
uv run --no-sync marketlens serve --mode demo
```

Demo mode is read-only and needs no GPU or credentials. Open a saved report with `marketlens view examples/reports/saas-sample.json`. Run an offline synthetic example with:

```bash
uv run --no-sync marketlens research examples/request.json --demo --output outputs/demo
uv run --no-sync marketlens view outputs/demo
```

## Research app with Kaggle inference

The local app accepts company websites and a brief, queues one active job, shows execution status and reports, and saves private human review labels under `outputs/`. A separate worker started by the app stages the request and runtime wheel; collection and GPU inference run on Kaggle.

```bash
uv sync --frozen --extra collection --extra viewer --extra validation --extra dev
uv run --no-sync python -m build
# Authenticate the Kaggle CLI locally; configure the kernel Secret below.
export KAGGLE_KERNEL=YOUR_USERNAME/NEW_KERNEL_SLUG
export KAGGLE_DATASET=YOUR_USERNAME/NEW_PRIVATE_RUNTIME_PREFIX
export MARKETLENS_WHEEL="$(realpath dist/*.whl)"
uv run --no-sync marketlens serve --mode local
```

Install/authenticate the Kaggle CLI before starting the worker. Create a new private GPU/internet-enabled Kaggle kernel, add `TAVILY_API_KEY` under **Add-ons → Secrets**, and grant that kernel access before configuring its slug. Each job creates its own private runtime dataset containing only the wheel, request, settings and job metadata. Kaggle authentication stays local; the remote runtime reads the search key from Kaggle Secrets. Polling is every 15 seconds, with a 3,600-second execution timeout. An uncertain submission stays blocked for operator reconciliation; it is never automatically resubmitted. Downloaded results must match the job, request and wheel hashes.

`serve --mode local --runner fixture` exercises the queue without Kaggle using synthetic sources. The local server binds to 127.0.0.1. Local mode is intended for your own machine. Public/demo mode provides read-only saved-report browsing.

## Source reliability and research

Source records preserve the final URL, redirect chain, original fetch time and content hash. Redirected pages outside the requested vendor domain are excluded. Live caches expire after 24 hours; reading a cache never refreshes its timestamp. Old snapshots with unknown fetch times remain explicitly unknown.

Research plans searches from the brief and evidence gaps, reviews claims, then synthesizes supported differences across companies. Missing pricing units or billing conditions remain gaps; conflicting structured prices for the same plan also remain unresolved. Heading/table context is retained. Embeddings are cached across runs when their revision is known.

Use `--refresh-sources` or `--settings settings.json` with `research`/`collect` for explicit configuration. A changed request, model revision or settings needs a new output directory. Reports use schema v2; the viewer continues to read v1 reports.

## CLI and notebooks

Create a request like `examples/request.json` using 2–3 unique names and public HTTPS websites:

```json
{
  "companies": [
    {"name": "Notion", "website": "https://www.notion.com"},
    {"name": "Asana", "website": "https://asana.com"}
  ],
  "brief": "Compare features, pricing conditions and integrations."
}
```

For direct CUDA research, install `--extra research` and set `TAVILY_API_KEY` locally (in `.env` or the environment), then run:

```bash
uv run --no-sync marketlens research examples/request.json --output outputs/live
uv run --no-sync marketlens view outputs/live
```

With `TAVILY_API_KEY` set locally, collect and stage a private Kaggle dataset:

```bash
uv run --no-sync marketlens collect examples/request.json --output outputs/collection
uv run --no-sync python scripts/prepare_kaggle.py \
  --sources outputs/collection/sources.json --dataset-id YOUR_USERNAME/PRIVATE_DATASET
```

Build the wheel first. Upload the staged files as a **private** dataset, attach it to [the snapshot notebook](notebooks/kaggle_snapshot.ipynb), and enable GPU/internet. Staging derives `request.json` from the supplied snapshot. Snapshot inference needs no search key. On another CUDA machine, pass `--sources outputs/collection/sources.json` to `research` with the matching request.

For [the live Kaggle notebook](notebooks/kaggle_research.ipynb), add `TAVILY_API_KEY` in Kaggle **Add-ons → Secrets** and grant that notebook access to it. Keep keys out of notebooks, requests, datasets and committed files. Existing environment variables take precedence over `.env`.

## Evidence and human review

Research uses bounded collection, company-scoped BM25/dense retrieval with reciprocal rank fusion, and a LangGraph supervisor/researcher loop. Reports expose cited excerpts, source URLs, collection dates, unknown findings and execution details. Citation/quote checks establish reference integrity; model-assisted semantic checks do not establish independent human quality. Review pricing conditions, source purpose and dates before relying on findings.

Export a private deterministic 50-record sample from enough **distinct-company** reports:

```bash
uv run --no-sync marketlens review outputs/run-a/report.json outputs/run-b/report.json \
  --output outputs/review
uv run --no-sync marketlens review-metrics outputs/review/review.json
```

The exporter freezes 20 dev and 30 test records, immutable report copies, `corpus.jsonl`, source hashes and model configuration/revision metadata. Connected company/domain groups stay wholly within one split, including transitive overlaps. Existing runs of the same companies cannot form a held-out split; insufficient disjoint groups cause an error. Missing model revisions remain missing; configuration hashes are not model-weight hashes. Existing exports cannot be overwritten.

Use `--dev-count` and `--test-count` for a smaller sample when reports contain fewer records; records are never duplicated to reach a target. Human verdicts start blank. Inspect each finding against its complete source context, then save `supported`, `unsupported` or `unclear` with a reviewer identity and notes through the local review form or `save_review`. The save API rejects changed frozen identities/content. Support rate uses human-labeled assertions, excludes unknown records, and counts unclear as not supported. Coverage and unknown rate are reported independently. Partial labels keep the human-evidence gate pending and any displayed support rate provisional.

`questions.jsonl` contains empty user-label slots for 10 dev, 20 test and 5 proposed unanswerable test questions. Supply each query, answerability, relevant evidence IDs and reviewer, and set `label_status` to `labeled`; unanswerable cases require explicit human confirmation and empty relevant IDs. These scaffolds are not gold labels. After labeling, run:

```bash
uv run --no-sync marketlens evaluate outputs/review/corpus.jsonl \
  outputs/review/questions.jsonl --split test --all-modes
```

Retrieval reports Recall@5/MRR@5 on answerable questions and empty-retrieval rate separately on unanswerable cases. Empty retrieval is not answer abstention. Use dev for tuning, then freeze settings before test evaluation. Independent human judgments and a valid held-out sample are still pending; no measured-quality claim is made.

The live runtime uses Qwen3-4B, multilingual E5 embeddings, FAISS and SQLite caching/checkpoints. See [third-party notices](THIRD_PARTY_NOTICES.md) for attribution and licenses.

## Public deployment

Deploy `streamlit_app.py` with Python 3.11+ and `requirements.txt` on Streamlit Community Cloud. Default startup is the read-only demo; do not configure local mode or Kaggle credentials there. The current saved sample is curated and still awaits human review. A read-only static viewer is deployed at the demo link above; the full local application remains Streamlit. Human semantic review is pending. Build the static viewer with `python scripts/build_public_demo.py`.

## Kaggle notebooks

[Notebook A](notebooks/research_a.ipynb) and [Notebook B](notebooks/research_b.ipynb) show GPU, inputs, per-stage progress, results and downloads. Run them as private background sessions through `kaggle kernels push`. The worker emits the same notebook with an exact job binding. Set `MARKETLENS_SOURCE_SNAPSHOT` to a matching locally collected snapshot for credential-free remote inference; omit it for live research through Kaggle Secrets. Account-specific metadata stays outside Git.
