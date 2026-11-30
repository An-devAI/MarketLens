"""Minimal, observable notebook used by CLI submissions."""


import hashlib


def research_notebook(expected=None, title='Company research'):
    def code(source):
        return {'cell_type': 'code', 'execution_count': None, 'metadata': {},
                'outputs': [], 'source': source.strip().splitlines(keepends=True)}

    def markdown(source):
        return {'cell_type': 'markdown', 'metadata': {}, 'source': [source]}

    cells = [markdown('# ' + title), code('''
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

EXPECTED = EXPECTED_BINDING
inputs = [p for p in Path('/kaggle/input').rglob('job.json')
          if EXPECTED is None or json.loads(p.read_text()) == EXPECTED]
assert len(inputs) == 1, 'Attach exactly one matching MarketLens runtime dataset'
DATA = inputs[0].parent
identity = json.loads(inputs[0].read_text())
wheels = list(DATA.glob('*.whl'))
assert len(wheels) == 1
assert hashlib.sha256(wheels[0].read_bytes()).hexdigest() == identity['wheel_sha256']
installed = subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet',
                            str(wheels[0]) + '[research]'], capture_output=True, text=True)
if installed.returncode:
    raise RuntimeError(installed.stderr[-4000:])
os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN'] = '1'
os.environ['USE_TF'] = '0'
os.environ['USE_FLAX'] = '0'
print('Runtime installed', flush=True)
'''.replace('EXPECTED_BINDING', repr(expected))), code('''
import importlib.metadata
import time

import pandas as pd
import torch
from IPython.display import FileLink, display

from marketlens.models import ResearchRequest, Settings
from marketlens.pipeline import run_research
from marketlens.report import render, report_summary

request = ResearchRequest.model_validate_json((DATA / 'request.json').read_text())
settings = Settings.model_validate_json((DATA / 'settings.json').read_text())
canonical = json.dumps(request.model_dump(), sort_keys=True, separators=(',', ':'), ensure_ascii=False)
assert hashlib.sha256(canonical.encode()).hexdigest() == identity['request_sha256']
assert torch.cuda.is_available(), 'Enable a GPU accelerator'
torch.manual_seed(42)
print('GPU:', torch.cuda.get_device_name(0), flush=True)
display(pd.DataFrame([c.model_dump() for c in request.companies]))
print(request.brief, flush=True)
'''), code('''
search = None
if (DATA / 'input_report.json').exists():
    mode = 'resynthesis'
elif (DATA / 'sources.json').exists():
    from marketlens.collection import SnapshotSearch
    search = SnapshotSearch(DATA / 'sources.json')
    assert search.request == request
    mode = 'snapshot'
else:
    from kaggle_secrets import UserSecretsClient
    os.environ['TAVILY_API_KEY'] = UserSecretsClient().get_secret('TAVILY_API_KEY')
    mode = 'live'
print('Sources:', mode, flush=True)

OUT = Path('/kaggle/working/result')
started = time.monotonic()
def progress(event):
    elapsed = event.pop('elapsed_seconds')
    print(f'[{elapsed:7.1f}s] ' + ' | '.join(f'{k}={v}' for k, v in event.items()), flush=True)

if mode == 'resynthesis':
    from marketlens.audit import report_digest
    from marketlens.models import ReportBundle
    from marketlens.providers import QwenModel
    from marketlens.synthesis import RESEARCH_VERSION, research_gaps, synthesize
    original = ReportBundle.model_validate_json((DATA / 'input_report.json').read_text())
    assert report_digest(original) == identity['parent_report_sha256']
    assert original.request == request
    model = QwenModel(settings.model, revision=settings.model_revision)
    gaps = research_gaps(request, original.claims)
    print('Synthesizing each criterion', flush=True)
    def synthesis_progress(event):
        print(event['criterion'], event['phase'], flush=True)
    result = synthesize(request, original.claims, gaps, model, original.evidence,
                        on_event=synthesis_progress)
    bundle = original.model_copy(update={'synthesis': result, 'gaps': gaps})
    bundle.manifest = dict(original.manifest, synthesis_version=RESEARCH_VERSION,
                           synthesis_input_tokens=model.input_tokens, synthesis_output_tokens=model.output_tokens)
    OUT.mkdir(parents=True, exist_ok=True)
else:
    bundle = run_research(request, settings, OUT, search=search, on_event=progress)
bundle.manifest.update(identity)
bundle.manifest['collection_mode'] = mode
runtime = {'gpu': torch.cuda.get_device_name(0), 'seconds': round(time.monotonic() - started, 1),
           'summary': report_summary(bundle), 'status': bundle.status,
           'versions': {name: importlib.metadata.version(name) for name in
                        ['marketlens', 'torch', 'transformers', 'sentence-transformers', 'langgraph', 'faiss-cpu']}}
(OUT / 'runtime.json').write_text(json.dumps(runtime, indent=2))
(OUT / 'report.json').write_text(bundle.model_dump_json(indent=2))
(OUT / 'report.md').write_text(render(bundle))
Path('/kaggle/working/report.json').write_text(bundle.model_dump_json())
Path('/kaggle/working/report.md').write_text(render(bundle))
'''), code('''
display(pd.DataFrame([report_summary(bundle)]))
display(pd.DataFrame([{'company': c.company, 'criterion': c.criterion,
                      'kind': c.kind, 'finding': c.text} for c in bundle.claims]))
print('Elapsed:', runtime['seconds'], 'seconds')
print('Warnings:', len(bundle.warnings))
'''), code('''
import shutil

shutil.make_archive('/kaggle/working/marketlens-result', 'zip', OUT)
for name in ['report.md', 'report.json', 'marketlens-result.zip']:
    display(FileLink('/kaggle/working/' + name))
''')]
    for index, cell in enumerate(cells):
        cell['id'] = hashlib.sha256((str(index) + ''.join(cell['source'])).encode()).hexdigest()[:12]
    return {'cells': cells, 'metadata': {
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
