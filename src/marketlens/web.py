"""Local submit/review UI and public read-only example viewer.

serve(mode, runner) launches Streamlit for the parent CLI. app(mode, runner)
is the entry point inside Streamlit; public/demo mode never opens the job store.
"""

import argparse
import copy
import fcntl
import os
import subprocess
import sys
import uuid
from pathlib import Path

from .jobs import JobStore
from .models import ReportBundle, ResearchRequest
from .report import render

PROJECT = Path(__file__).resolve().parents[2]


def serve(mode='public', runner='kaggle'):
    if mode not in ('local', 'public', 'demo') or runner not in ('kaggle', 'fixture'):
        raise ValueError('Invalid application mode or runner')
    if mode == 'local':
        from .worker import outputs_root
        root = outputs_root()
        root.mkdir(parents=True, exist_ok=True)
        with (root / 'worker.log').open('a') as log:
            subprocess.Popen([sys.executable, '-m', 'marketlens.worker', '--runner', runner],
                             stdout=log, stderr=log, start_new_session=True)
    subprocess.run([sys.executable, '-m', 'streamlit', 'run',
                    str(Path(__file__).with_name('app_entry.py')), '--server.address', '127.0.0.1',
                    '--server.headless', 'true', '--browser.gatherUsageStats', 'false',
                    '--', '--mode', mode, '--runner', runner], check=True)


def show_report(st, path, *, synthetic=False):
    bundle = ReportBundle.model_validate_json(Path(path).read_text(encoding='utf-8'))
    if synthetic or any('SYNTHETIC' in e.title for e in bundle.evidence):
        st.warning('Synthetic fixture — not factual company research')
    elif 'sample_origin' in bundle.manifest:
        st.info('Curated source excerpts · human review pending')
    else:
        st.caption('Generated report · human review pending')
    summary, comparison, evidence, execution = st.tabs(['Summary', 'Comparison', 'Evidence', 'Execution'])
    with summary:
        st.write(bundle.request.brief)
        st.write({'companies': len(bundle.request.companies), 'status': bundle.status,
                  'sources': len({e.url for e in bundle.evidence})})
        if bundle.synthesis:
            for point in bundle.synthesis.comparisons:
                st.write(point.text)
            st.caption('Comparative findings are model reviewed; inspect their citations in Comparison.')
        else:
            st.caption('This saved example has no automated comparative synthesis.')
    markdown = render(bundle)
    with comparison:
        st.markdown(markdown, unsafe_allow_html=False)
        st.download_button('Download Markdown', markdown, file_name='marketlens-report.md')
        st.download_button('Download JSON', bundle.model_dump_json(indent=2),
                           file_name='marketlens-report.json')
    with evidence:
        for claim in bundle.claims:
            with st.expander(f'{claim.company} · {claim.criterion}: {claim.text}'):
                st.write({'kind': claim.kind, 'quote': claim.quote})
                for item in bundle.evidence:
                    if item.id in claim.evidence_ids:
                        st.text(item.text)
                        st.write(item.url)
                        st.caption(f'Collected {item.fetched_at} · {item.id}')
    with execution:
        st.json(bundle.manifest)
        st.write(bundle.warnings)


def review_form(st, root):
    paths = sorted(path for path in root.rglob('review.json')
                   if path.is_file() and path.resolve().is_relative_to(root))
    st.subheader('Human review')
    st.caption('Labels stay under outputs/. Pending labels require a human reviewer.')
    if not paths:
        st.info('Export a frozen review scaffold with the review CLI before labeling.')
        return
    from .review import evaluate_review, load_review, save_review
    path = st.selectbox('Review export', paths, format_func=lambda p: str(p.relative_to(root)))
    try:
        review = load_review(path)
        st.json(evaluate_review(review))
        row_id = st.selectbox('Record', [row['id'] for row in review['records']])
        row = next(row for row in review['records'] if row['id'] == row_id)
        st.json(row['claim'])
        for item in row['evidence']:
            st.text(item['text'])
            st.write(item['url'])
        with st.form('human-review-' + row_id):
            labels = ['Pending', 'supported', 'unsupported', 'unclear']
            label = st.selectbox('Verdict', labels,
                                 index=labels.index(row['verdict'] or 'Pending'))
            reviewer = st.text_input('Reviewer', value=row['reviewer'])
            notes = st.text_area('Review notes', value=row['notes'])
            submitted = st.form_submit_button('Save human review')
        if submitted:
            with path.with_suffix('.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                current = load_review(path)
                changed = next(r for r in current['records'] if r['id'] == row_id)
                if changed != row:
                    raise ValueError('This record changed in another session; reload before saving')
                updated = copy.deepcopy(current)
                edited = next(r for r in updated['records'] if r['id'] == row_id)
                edited.update(verdict=None if label == 'Pending' else label,
                              reviewer=reviewer.strip(), notes=notes)
                save_review(path, updated, expected=current)
            st.success('Human review saved locally')
    except (ValueError, OSError, KeyError) as exc:
        st.error(str(exc))


def app(mode='public', runner='kaggle'):
    import streamlit as st
    if mode not in ('local', 'public', 'demo') or runner not in ('kaggle', 'fixture'):
        raise ValueError('Invalid application mode or runner')
    st.set_page_config(page_title='MarketLens', layout='wide')
    st.title('MarketLens')
    st.caption('Compare 2–3 companies using inspectable public evidence')
    if mode in ('public', 'demo'):
        st.caption('Public demo · read-only · job execution disabled')
        show_report(st, Path(__file__).with_name('data') / 'saas-sample.json')
        return
    from .worker import outputs_root
    root = outputs_root()
    store = JobStore(root / 'jobs.sqlite')
    st.caption('Local workspace · ' + ('synthetic CPU fixture' if runner == 'fixture'
                                     else 'live Kaggle research via Kaggle Secrets'))
    st.session_state.setdefault('run_nonce', uuid.uuid4().hex)
    if st.button('Prepare a new run'):
        st.session_state['run_nonce'] = uuid.uuid4().hex
        st.info('The next submission can create a new run after an earlier run finishes.')
    with st.form('research-request'):
        companies = []
        for index in range(3):
            left, right = st.columns(2)
            name = left.text_input(f'Company {index + 1} name')
            website = right.text_input(f'Company {index + 1} HTTPS website')
            if name.strip() or website.strip():
                companies.append({'name': name.strip(), 'website': website.strip()})
        brief = st.text_area('Research brief', value='Compare these companies using public evidence',
                             max_chars=2000)
        refresh = st.checkbox('Refresh sources', value=False)
        submitted = st.form_submit_button('Queue research')
    if submitted:
        try:
            request = ResearchRequest.model_validate({'companies': companies, 'brief': brief.strip()})
            if runner == 'kaggle':
                from .runners import KaggleConfig
                KaggleConfig.from_env()
            job = store.enqueue(request, settings={'refresh_sources': refresh}, runner=runner,
                                wheel_path=os.environ.get('MARKETLENS_WHEEL'),
                                run_nonce=st.session_state['run_nonce'])
            st.success(f"Job {job['id']}: {job['state']}")
        except (ValueError, OSError) as exc:
            st.error(str(exc))
    st.subheader('Jobs')
    st.caption('Refresh to see confirmed progress; only one job can be active.')
    st.button('Refresh jobs')
    jobs = store.list()
    st.dataframe([{'job_id': j['id'], 'state': j['state'], 'runner': j['runner'],
                   'companies': ', '.join(c['name'] for c in j['request']['companies'])}
                  for j in jobs], hide_index=True)
    if jobs:
        selected = st.selectbox('Job', [j['id'] for j in jobs])
        job = store.get(selected)
        if job['runtime'].get('kernel'):
            st.link_button('Open Kaggle job', 'https://www.kaggle.com/code/' + job['runtime']['kernel'])
        if job['error']:
            st.warning(job['error'])
        if job['state'] == 'queued' and st.button('Cancel queued job'):
            try:
                store.cancel(job['id'])
                st.success('Queued job cancelled')
            except ValueError as exc:
                st.error(str(exc))
        path = root / 'jobs' / job['id'] / 'report.json'
        if job['state'] == 'succeeded' and path.is_file():
            try:
                show_report(st, path, synthetic=job['runner'] == 'fixture')
            except (ValueError, OSError) as exc:
                st.error(str(exc))
    review_form(st, root)


def entrypoint():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['public', 'demo', 'local'], default='public')
    parser.add_argument('--runner', choices=['kaggle', 'fixture'], default='kaggle')
    args = parser.parse_args()
    app(args.mode, args.runner)
