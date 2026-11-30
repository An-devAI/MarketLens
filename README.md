# MarketLens

Company research and competitive analysis with inspectable source evidence. Compare 2–3 companies across products, pricing, customers, integrations and positioning, then export an English report with citations.

## Demo

[Sample comparison](examples/reports/saas-sample.md) · [Two-minute walkthrough](docs/demo/walkthrough.mp4) · [Captions](docs/demo/walkthrough.srt)

![MarketLens comparison viewer](docs/demo/comparison.png)

The sample uses curated excerpts from collected company pages. The silent walkthrough presents four viewer screens. Neither is an unedited model-generated report.

## Features

- Collect public company pages with bounded search and document budgets.
- Coordinate research with a LangGraph supervisor/researcher workflow.
- Retrieve company-specific evidence using BM25, dense retrieval and reciprocal rank fusion.
- Check citation identifiers and quoted text, assess source context, and mark insufficient evidence as unknown.
- Resume cached research and inspect comparisons, source excerpts and execution details in a local Streamlit viewer.
- Export Markdown and JSON reports with source URLs and collection timestamps.

## Quick start

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/An-devAI/MarketLens.git
cd MarketLens
uv sync --frozen --extra viewer
uv run --no-sync marketlens view examples/reports/saas-sample.json
```

This opens the saved sample without a GPU or API key. To run the complete offline demo with synthetic sources:

```bash
uv run --no-sync marketlens research examples/request.json --demo --output outputs/demo
uv run --no-sync marketlens view outputs/demo
```

Synthetic demo content demonstrates application behavior; it is not factual company research.

## Research your own companies

Edit `examples/request.json` or create your own request:

```json
{
  "companies": [
    {"name": "Notion", "website": "https://www.notion.com"},
    {"name": "Asana", "website": "https://asana.com"}
  ],
  "brief": "Compare product features, pricing conditions and integrations."
}
```

Provide 2–3 unique company names and HTTPS websites. Reports compare five criteria: product, pricing, customers, integrations and positioning.

### Live research on CUDA

Enable a CUDA GPU and internet access for model downloads and collection:

```bash
uv sync --frozen --extra research --extra viewer
cp .env.example .env
# Set TAVILY_API_KEY in .env.
uv run --no-sync marketlens research examples/request.json --output outputs/live
uv run --no-sync marketlens view outputs/live
```

Existing environment variables take precedence over `.env`. Default limits are 30 search attempts, 30 documents and two follow-up rounds. Reuse the same output directory with the same request/settings to resume; use a new directory for a different request.

### Collect locally, research on Kaggle

```bash
uv sync --frozen --extra collection --extra dev
# Set TAVILY_API_KEY in .env before collecting.
uv run --no-sync marketlens collect examples/request.json --output outputs/collection
uv run --no-sync python -m build
uv run --no-sync python scripts/prepare_kaggle.py --sources outputs/collection/sources.json --dataset-id YOUR_USERNAME/marketlens-runtime
```

Upload the staged files to your Kaggle Dataset. Open [the snapshot notebook](notebooks/kaggle_snapshot.ipynb), attach that dataset, enable GPU and internet, then run its cells. Download the result archive from `/kaggle/working`. Snapshot research uses only the collected pages and needs no search API key on Kaggle.

Alternatively, [the live research notebook](notebooks/kaggle_research.ipynb) collects sources on Kaggle using `TAVILY_API_KEY` from Kaggle Secrets.

A collected snapshot can also be used on another CUDA machine:

```bash
uv run --no-sync marketlens research examples/request.json --sources outputs/collection/sources.json --output outputs/live
```

## Results and evidence

Each output directory contains `report.md`, `report.json` and an evidence corpus. Open the directory with `marketlens view` to explore Comparison, Evidence and Execution tabs or download the Markdown report.

Citation checks establish reference and quote integrity. Review meaning, pricing conditions and collection dates before relying on a finding. Vendor statements are attributed claims; missing evidence appears as unknown.

## Architecture

```mermaid
flowchart LR
  Request --> Supervisor --> Researcher
  Researcher --> Collection[Search and page cache]
  Collection --> Corpus[Evidence corpus]
  Corpus --> Retrieval[BM25 + dense / RRF]
  Retrieval --> Analysis[Analysis and citation checks]
  Analysis --> Supervisor
  Analysis --> Report[Markdown / JSON report]
  Report --> Viewer[Streamlit viewer]
```

The live runtime uses Qwen3-4B, multilingual E5 embeddings, FAISS and SQLite caching/checkpoints. See [third-party notices](THIRD_PARTY_NOTICES.md) for attribution and license notices.
