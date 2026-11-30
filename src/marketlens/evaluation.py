"""Retrieval evaluation on user-labeled questions, separate from claim review."""

from .retrieval import Retriever


def evaluate(evidence, questions, modes=('bm25',), encoder=None, split='test'):
    if split not in ('dev', 'test'):
        raise ValueError('Invalid evaluation split')
    known = {e.id: e for e in evidence}
    if len(known) != len(evidence):
        raise ValueError('Duplicate evidence IDs')
    groups: dict[str, str] = {}
    for question in questions:
        group = question.get('report_sha256')
        if group and groups.setdefault(group, question['split']) != question['split']:
            raise ValueError('Report/company groups must not cross question splits')
    selected = [q for q in questions if q['split'] == split]
    if not selected:
        raise ValueError('No labeled answerable questions in selected split')
    for q in selected:
        if (('label_status' in q and q['label_status'] != 'labeled') or q.get('relevant_ids') is None
                or not q.get('query', '').strip()):
            raise ValueError('Question labels are pending; a user must supply query and relevance judgments')
        if 'answerable' in q and type(q['answerable']) is not bool:
            raise ValueError('A user must label answerability')
        if 'label_status' in q and not q.get('reviewer', '').strip():
            raise ValueError('User-labeled questions require a reviewer identity')
        if not isinstance(q['relevant_ids'], list) or len(set(q['relevant_ids'])) != len(q['relevant_ids']):
            raise ValueError('Relevant IDs must be a unique list')
        if not set(q['relevant_ids']) <= known.keys():
            raise ValueError('Benchmark references missing evidence')
        if q.get('company') and any(known[eid].company != q['company'] for eid in q['relevant_ids']):
            raise ValueError('Relevant evidence belongs to another company')
        if 'answerable' in q and q['answerable'] != bool(q['relevant_ids']):
            raise ValueError('Answerability and relevant IDs disagree')
    answerable = [q for q in selected if q['relevant_ids']]
    unanswerable = [q for q in selected if not q['relevant_ids']]
    if not answerable:
        raise ValueError('No labeled answerable questions in selected split')
    results = {}
    for mode in modes:
        retriever = Retriever(evidence, mode, encoder)
        recall, reciprocal = [], []
        for q in answerable:
            ids = [e.id for e in retriever.search(q['query'], q.get('company'), 5)]
            relevant = set(q['relevant_ids'])
            recall.append(len(relevant.intersection(ids)) / len(relevant))
            reciprocal.append(next((1 / (i + 1) for i, eid in enumerate(ids) if eid in relevant), 0))
        empty = sum(not retriever.search(q['query'], q.get('company'), 5) for q in unanswerable)
        results[mode] = {'recall_at_5': sum(recall) / len(recall),
                         'mrr_at_5': sum(reciprocal) / len(reciprocal), 'n': len(recall),
                         'unanswerable_n': len(unanswerable),
                         'unanswerable_empty_retrieval_rate': empty / len(unanswerable) if unanswerable else None}
    return {'split': split, 'results': results,
            'note': 'User-labeled retrieval metrics only. Empty retrieval is not answer abstention or claim support; human semantic review remains separate.'}
