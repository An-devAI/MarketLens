import hashlib
import math
import re
from collections import Counter

from .models import Evidence
from .source_policy import source_document


def tokens(text):
    return re.findall(r"\w+", text.casefold())


def _contextual_blocks(text):
    """Carry Markdown heading ancestry and table column headers into each split."""
    headings: dict[int, str] = {}
    for paragraph in re.split(r"\n\s*\n", text):
        lines = paragraph.strip().splitlines()
        pending: list[str] = []
        i = 0
        while i < len(lines):
            heading = re.match(r"^(#{1,6})\s+(.+)$", lines[i])
            table = (i + 1 < len(lines) and "|" in lines[i]
                     and re.fullmatch(r"\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*",
                                      lines[i + 1]))
            if heading or table:
                if pending:
                    yield "\n".join(pending), "\n".join(headings.values())
                    pending = []
                if heading:
                    level = len(heading[1])
                    headings = {depth: value for depth, value in headings.items() if depth < level}
                    headings[level] = lines[i]
                    i += 1
                    continue
                header = "\n".join(lines[i:i + 2])
                i += 2
                rows: list[str] = []
                while i < len(lines) and "|" in lines[i]:
                    rows.append(lines[i])
                    i += 1
                # Each row is independently useful evidence and keeps its column labels.
                context = "\n".join([*headings.values(), header])
                for row in rows:
                    yield row, context
                if not rows:
                    yield header, "\n".join(headings.values())
                continue
            pending.append(lines[i])
            i += 1
        if pending:
            yield "\n".join(pending), "\n".join(headings.values())


def chunk_document(company, url, title, text, fetched_at, tokenizer=None):
    """Split paragraphs while repeating heading ancestry and table headers.

    Plain paragraph splits retain their historical text and evidence IDs.
    """
    result = []
    digest = hashlib.sha256(text.encode()).hexdigest()
    for paragraph, context in _contextual_blocks(text):
        if tokenizer:
            ids = tokenizer.encode(paragraph, add_special_tokens=False)
            context_size = len(tokenizer.encode(context, add_special_tokens=False)) if context else 0
            size = max(1, 350 - context_size)
            stride = max(1, size - min(30, size // 4)) if context else 320
            pieces = [tokenizer.decode(ids[i:i + size]) for i in range(0, len(ids), stride)]
        else:
            words = paragraph.split()
            size = max(1, 200 - len(context.split()))
            stride = max(1, size - min(20, size // 4)) if context else 180
            pieces = [" ".join(words[i:i + size]) for i in range(0, len(words), stride)]
        for piece in pieces:
            if context:
                piece = context + "\n\n" + piece
            identifier = hashlib.sha256((company + url + piece).encode()).hexdigest()[:16]
            result.append(Evidence(id=identifier, company=company, url=url, title=title,
                                   text=piece, fetched_at=fetched_at, content_hash=digest))
    return result


def chunk_source_document(company, document, title="", tokenizer=None):
    """Chunk an admitted document using its final citation URL and real fetch time.

    Caller must apply source_decision(final_url, website, criterion) first.
    The positional chunk_document API remains available for existing clients.
    """
    document = source_document(document, document["requested_url"])
    evidence = chunk_document(company, document["final_url"],
                              title or document.get("title", document["final_url"]),
                              document["text"], document["fetched_at"], tokenizer)
    metadata = {key: document[key] for key in ('source_id', 'requested_url', 'redirect_chain')}
    return [item.model_copy(update=metadata) for item in evidence]


class Retriever:
    def __init__(self, evidence, mode="bm25", encoder=None):
        self.evidence = evidence
        self.mode = mode
        self.encoder = encoder
        self.docs = [tokens(e.title + " " + e.text) for e in evidence]
        self.length = sum(map(len, self.docs)) / max(len(self.docs), 1)
        self.vectors = None
        if mode != "bm25" and evidence:
            import faiss
            import numpy as np
            vectors = np.asarray(encoder.encode(["passage: " + e.title + "\n" + e.text for e in evidence],
                                  normalize_embeddings=True), dtype="float32")
            self.vectors = faiss.IndexFlatIP(vectors.shape[1])
            self.vectors.add(vectors)

    def search(self, query, company=None, k=6):
        candidates = [i for i, e in enumerate(self.evidence)
                      if company is None or e.company == company]
        if not candidates:
            return []
        q = tokens(query)
        scores = {}
        for i in candidates:
            counts = Counter(self.docs[i])
            score = 0.0
            for word in set(q):
                df = sum(word in self.docs[j] for j in candidates)
                idf = math.log(1 + (len(candidates)-df+0.5)/(df+0.5))
                tf = counts[word]
                score += idf * tf * 2.5 / (tf + 1.5 * (0.25 + 0.75 *
                         len(self.docs[i])/max(self.length, 1)))
            if score > 0:
                scores[i] = score
        sparse = sorted(scores, key=lambda i: (-scores[i], i))
        if self.mode == "bm25":
            ranking = sparse
        else:
            import numpy as np
            if self.vectors is None:
                raise RuntimeError("Dense index is unavailable")
            vector = np.asarray(self.encoder.encode(["query: " + query],
                                normalize_embeddings=True), dtype="float32")
            _, indexes = self.vectors.search(vector, len(self.evidence))
            dense = [int(i) for i in indexes[0] if int(i) in candidates]
            if self.mode == "dense":
                ranking = dense
            else:
                fused: dict[int, float] = {}
                for ordered in (sparse, dense):
                    for rank, i in enumerate(ordered):
                        fused[i] = fused.get(i, 0.0) + 1 / (60 + rank + 1)
                ranking = sorted(fused, key=lambda i: (-fused[i], i))
        return [self.evidence[i] for i in ranking[:k]]


class CachedEncoder:
    """Reuse passage embeddings across growing indexes within one research run."""

    def __init__(self, encoder, persistent=None, namespace=""):
        self.persistent = persistent
        self.namespace = namespace
        self.encoder = encoder
        self.tokenizer = getattr(encoder, "tokenizer", None)
        self.cache: dict[tuple[str, bool], object] = {}

    def encode(self, texts, normalize_embeddings=True):
        import numpy as np

        def disk_key(text):
            return "embedding:" + hashlib.sha256((self.namespace + str(normalize_embeddings) + text).encode()).hexdigest()
        if self.persistent is not None:
            for text in texts:
                if (text, normalize_embeddings) not in self.cache:
                    cached = self.persistent.get(disk_key(text))
                    if cached is not None:
                        self.cache[(text, normalize_embeddings)] = np.asarray(cached, dtype="float32")
        missing = list(dict.fromkeys(text for text in texts
                                    if (text, normalize_embeddings) not in self.cache))
        if missing:
            vectors = self.encoder.encode(missing, normalize_embeddings=normalize_embeddings)
            for text, vector in zip(missing, vectors, strict=True):
                self.cache[(text, normalize_embeddings)] = vector
                if self.persistent is not None:
                    self.persistent.put(disk_key(text), np.asarray(vector).tolist())
        return np.asarray([self.cache[(text, normalize_embeddings)] for text in texts],
                          dtype="float32")
