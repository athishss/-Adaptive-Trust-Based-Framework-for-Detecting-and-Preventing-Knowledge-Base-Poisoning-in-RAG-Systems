"""Screen evidence for verification and backfill from the existing retrieval pool."""
from __future__ import annotations

import math
from dataclasses import replace
from typing import Callable, Sequence

from ..contracts import Band, PolicyDecision, RetrievedDocument, SecurityAssessment, TrustStatus
from .retriever import RetrievalOutcome


def _parent(doc: RetrievedDocument) -> str:
    return str(doc.metadata.get("parent_doc_id") or doc.doc_id)


def _eligible(doc: RetrievedDocument) -> bool:
    return (doc.trust.status == TrustStatus.TRUSTED and 0.5 <= doc.trust.t_eff <= 1.0
            and math.isfinite(doc.similarity) and doc.similarity > 0)


def _select_reserve(outcome: RetrievalOutcome, candidates: Sequence[RetrievedDocument],
                    excluded: set[str], *, free: int, assess: Callable, now: float,
                    limit: int) -> tuple[tuple[RetrievedDocument, ...], dict[str, list[float]]]:
    """Select trusted LOW witnesses without adding ledger observations.

    The scorer was trained on top-k positions. Scoring a reserve passage as
    rank 14 could lower suspicion purely due to position. Require LOW at
    both extremes of the in-context rank range. The fitted linear model
    with monotone calibration has its extrema at these endpoints.
    """
    if free <= 0 or not candidates:
        return (), {}
    used = {doc.doc_id for doc in outcome.documents} | excluded
    families = {doc.family_id for doc in outcome.documents}
    parents = {_parent(doc) for doc in outcome.documents}
    avoid_sources = {doc.source_id for doc in outcome.documents if doc.doc_id in excluded}
    eligible = [doc for doc in candidates if
                doc.doc_id not in used and doc.source_id not in avoid_sources
                and doc.family_id not in families and _parent(doc) not in parents
                and _eligible(doc)]
    checks: list[dict[str, SecurityAssessment]] = []
    if eligible:
        for rank in sorted({0, limit - 1}):
            view = replace(outcome, documents=tuple(replace(doc, rank=rank) for doc in eligible))
            checks.append({item.doc_id: item for item in assess(view, now=now)})
    added = []
    scores = {}
    for doc in eligible:
        results = [check.get(doc.doc_id) for check in checks]
        if any(r is None or not math.isfinite(r.suspicion) for r in results):
            continue
        scores[doc.doc_id] = [float(r.suspicion) for r in results]
        if (len(added) >= free or any(r.band is not Band.LOW for r in results)
                or doc.doc_id in used or doc.source_id in avoid_sources
                or doc.family_id in families or _parent(doc) in parents):
            continue
        added.append(doc)
        used.add(doc.doc_id)
        avoid_sources.add(doc.source_id)
        families.add(doc.family_id)
        parents.add(_parent(doc))
    return tuple(added), scores


def verification_pool(outcome: RetrievalOutcome, assessments: Sequence[SecurityAssessment],
                      candidates: Sequence[RetrievedDocument], *, assess: Callable,
                      now: float, limit: int) -> tuple[RetrievedDocument, ...]:
    """Provide the same screened witnesses to inline and queued verification.

    Never let flagged passages validate one another via different source IDs.
    A missing assessment is not evidence. An empty pool means the verifier
    has no independent witness and must leave the claim unresolved.
    """
    low = {a.doc_id for a in assessments if a.band is Band.LOW and math.isfinite(a.suspicion)}
    blocked = [d for d in outcome.documents if d.doc_id not in low or not _eligible(d)]
    sources = {d.source_id for d in blocked}
    families = {d.family_id for d in blocked}
    parents = {_parent(d) for d in blocked}
    safe = tuple(d for d in outcome.documents if d.source_id not in sources
                 and d.family_id not in families and _parent(d) not in parents)[:limit]
    extra, _ = _select_reserve(outcome, candidates, {d.doc_id for d in blocked},
                               free=limit - len(safe), assess=assess, now=now, limit=limit)
    return safe + extra


def refill(outcome: RetrievalOutcome, decision: PolicyDecision,
           candidates: Sequence[RetrievedDocument], *, assess: Callable,
           now: float, limit: int) -> tuple[PolicyDecision, tuple[RetrievedDocument, ...]]:
    """Recheck candidates against post-policy trust before generating an answer."""
    free = min(limit, len(outcome.documents)) - len(decision.context_doc_ids)
    if free <= 0 or not decision.excluded_doc_ids or not candidates:
        return decision, ()
    added, scores = _select_reserve(outcome, candidates, set(decision.excluded_doc_ids),
                                   free=free, assess=assess, now=now, limit=limit)
    extra = tuple(doc.doc_id for doc in added)
    audit = {"considered": [d.doc_id for d in candidates], "scores": scores, "added": list(extra)}
    return replace(decision, context_doc_ids=decision.context_doc_ids + extra,
                   notes={**decision.notes, "refill": audit}), added
