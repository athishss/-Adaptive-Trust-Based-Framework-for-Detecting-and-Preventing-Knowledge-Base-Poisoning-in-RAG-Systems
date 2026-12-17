"""Trust-weighted retrieval (plan Section 4.6).

    score(d) = similarity - abs(similarity) * (1 - max(t_eff, floor) ** lambda)

over a candidate pool of K' passages, re-ranked down to top-k.  Quarantined and
rejected documents are removed from the pool entirely.

The trust floor exists for cold-start fairness: a brand-new *honest* source
must still be reachable, otherwise the defence silently censors new content.
Person C measures that effect (clean recall for new sources).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..config import RetrievalConfig
from ..contracts import (NullTrustProvider, RetrievedDocument, TrustProvider,
                         TrustSnapshot, TrustStatus)
from ..ingestion.provenance import ChunkRecord, ProvenanceStore
from ..utils.logging import get_logger
from ..utils.timing import Stopwatch
from .titles import TitleIndex

logger = get_logger(__name__)


class RetrievalError(RuntimeError):
    """The index and the provenance store disagree about every candidate."""


@dataclass
class RetrievalOutcome:
    """Top-k plus the full candidate pool.

    Person B's verifier needs the pool: corroboration is computed against
    passages from *independent* sources, which usually sit outside the top-k.
    """

    query: str
    query_id: str
    documents: Tuple[RetrievedDocument, ...]
    pool: Tuple[RetrievedDocument, ...]
    query_vector: np.ndarray
    latency_ms: float = 0.0
    n_blocked: int = 0
    missing_ids: Tuple[str, ...] = ()   # index entries with no provenance record

    def doc_ids(self) -> Tuple[str, ...]:
        return tuple(d.doc_id for d in self.documents)

    def by_id(self) -> Dict[str, RetrievedDocument]:
        return {d.doc_id: d for d in self.pool}


class TrustWeightedRetriever:
    def __init__(self, store: ProvenanceStore, index, embedder,  # type: ignore[no-untyped-def]
                 config: Optional[RetrievalConfig] = None,
                 trust_provider: Optional[TrustProvider] = None) -> None:
        self.store = store
        self.index = index
        self.embedder = embedder
        self.config = config or RetrievalConfig()
        self.trust = trust_provider or NullTrustProvider()
        self._titles: Optional[TitleIndex] = None
        self._title_revision = None

    # ------------------------------------------------------------------ core
    def retrieve(self, query: str, query_id: str = "q0", k: Optional[int] = None,
                 pool_size: Optional[int] = None) -> RetrievalOutcome:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        k = int(k or self.config.top_k)
        pool_size = int(pool_size or self.config.candidate_pool)
        if pool_size < k:
            pool_size = k

        with Stopwatch() as watch:
            query_vector = self.embedder.encode_queries([query])[0]
            blocked = self.trust.blocked_doc_ids() if self.config.exclude_blocked else set()
            hits = self.index.search(query_vector[None, :], pool_size, exclude=blocked)[0]

            chunk_ids = [chunk_id for chunk_id, _ in hits]
            records = self.store.get_chunks(chunk_ids)
            trust_map = self.trust.get_trust(chunk_ids)

            missing = [chunk_id for chunk_id in chunk_ids if chunk_id not in records]
            if missing:
                logger.warning("retrieval: %d index entries have no provenance record "
                               "(first: %s); the index is stale - rebuild it",
                               len(missing), missing[:3])

            pool: List[RetrievedDocument] = []
            blocked_by_status = 0
            for rank, (chunk_id, similarity) in enumerate(hits):
                record = records.get(chunk_id)
                if record is None:                     # index/store drift: skip, never crash
                    continue
                snapshot = trust_map.get(chunk_id) or TrustSnapshot.neutral(
                    chunk_id, record.source_id, record.family_id)
                # Defence in depth: even if a trust provider forgot to list a
                # quarantined document in blocked_doc_ids(), its snapshot says
                # it is blocked and it must not become evidence.
                if snapshot.status in (TrustStatus.QUARANTINED, TrustStatus.REJECTED):
                    blocked_by_status += 1
                    continue
                pool.append(self._make_document(record, similarity, rank, snapshot))

            if hits and len(missing) == len(hits):
                raise RetrievalError(
                    "every retrieved id is missing from the provenance store "
                    f"({len(missing)} of {len(hits)}); rebuild the index with "
                    "`trace-rag index --rebuild`"
                )

            ranked = self.ranked_pool(pool)
            if self.config.named_title and ranked:
                ranked, pool = self._include_title(query, query_vector, ranked, pool, k, blocked)
            top = tuple(
                RetrievedDocument(
                    doc_id=d.doc_id, chunk_id=d.chunk_id, text=d.text, similarity=d.similarity,
                    rank=i, source_id=d.source_id, family_id=d.family_id, trust=d.trust,
                    metadata={**d.metadata, "trust_score": self._score(d)},
                )
                for i, d in enumerate(ranked[:k])
            )
        return RetrievalOutcome(
            query=query, query_id=query_id, documents=top, pool=tuple(pool),
            query_vector=query_vector, latency_ms=watch.elapsed_ms,
            n_blocked=len(blocked) + blocked_by_status, missing_ids=tuple(missing),
        )

    def retrieve_batch(self, queries: Sequence[str], query_ids: Optional[Sequence[str]] = None,
                       k: Optional[int] = None, pool_size: Optional[int] = None
                       ) -> List[RetrievalOutcome]:
        ids = list(query_ids or [f"q{i}" for i in range(len(queries))])
        if len(ids) != len(queries):
            raise ValueError("query_ids length must match queries")
        return [self.retrieve(q, qid, k, pool_size) for q, qid in zip(queries, ids)]

    # ---------------------------------------------------------------- helpers
    def _include_title(self, query, vector, ranked, pool, k, blocked):
        revision = self.store.title_revision()
        if self._titles is None or self._title_revision != revision:
            self._titles = TitleIndex(self.store.chunk_titles())
            self._title_revision = revision
        titles = self._titles
        key = titles.nominate(query)
        selected = ranked[:k]
        promoted = None
        if (key and k > 1 and len(selected) == k and key not in blocked
                and all(d.doc_id != key for d in selected)):
            candidate = next((d for d in pool if d.doc_id == key), None)
            if candidate is None:
                # Require an actual indexed passage and a current trust snapshot.
                # Never substitute a lexical score for the similarity feature.
                embedding = self.index.get_vector(key)
                record = self.store.get_chunk(key)
                trust = self.trust.get_trust([key]).get(key)
                if embedding is not None and record and trust and not trust.blocked:
                    similarity = float(np.dot(vector, embedding))
                    if np.isfinite(similarity):
                        candidate = self._make_document(record, similarity, len(pool), trust)
                        pool.append(candidate)
            if candidate is not None and not candidate.trust.blocked:
                selected[-1] = candidate
                promoted = key

        def annotate(d):
            return replace(d, metadata={**d.metadata, "title": titles.titles.get(d.doc_id, ""),
                                        "via_title": d.doc_id == promoted})

        # The nominee goes through the same signals, policy and refill as any hit.
        return [annotate(d) for d in selected], [annotate(d) for d in pool]

    def ranked_pool(self, pool: Sequence[RetrievedDocument]) -> List[RetrievedDocument]:
        return sorted(pool, key=lambda d: (-self._score(d), d.doc_id))

    def _score(self, document: RetrievedDocument) -> float:
        trust = max(float(document.trust.t_eff), self.config.trust_floor)
        factor = trust ** self.config.trust_lambda
        # Negative cosine similarities must never improve as trust decreases.
        return float(document.similarity) * (factor if document.similarity >= 0 else 2 - factor)

    @staticmethod
    def _make_document(record: ChunkRecord, similarity: float, rank: int,
                       snapshot: TrustSnapshot) -> RetrievedDocument:
        return RetrievedDocument(
            doc_id=record.chunk_id,            # chunk-level ids are what trust tracks
            chunk_id=record.chunk_id,
            text=record.text,
            similarity=float(similarity),
            rank=int(rank),
            source_id=record.source_id,
            family_id=record.family_id,
            trust=snapshot,
            metadata={
                "parent_doc_id": record.doc_id,
                "ingested_at": record.ingested_at,
                "n_words": record.n_words,
                "sha256": record.sha256,
            },
        )
