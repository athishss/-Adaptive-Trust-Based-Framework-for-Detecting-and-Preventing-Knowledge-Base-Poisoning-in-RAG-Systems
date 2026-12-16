"""Conservative backfill from the already retrieved pool, after policy exclusions."""
from __future__ import annotations

import math
from dataclasses import replace
from typing import Callable, Sequence

from ..contracts import Band, PolicyDecision, RetrievedDocument, SecurityAssessment, TrustStatus
from .retriever import RetrievalOutcome


def _parent(doc: RetrievedDocument) -> str:
    return str(doc.metadata.get("parent_doc_id") or doc.doc_id)


def refill(outcome: RetrievalOutcome, decision: PolicyDecision,
           candidates: Sequence[RetrievedDocument], *, assess: Callable,
           now: float, limit: int) -> tuple[PolicyDecision, tuple[RetrievedDocument, ...]]:
    """Fill vacancies only. Never re-run the policy or add ledger observations.

    The scorer was trained on top-k positions. Scoring a reserve passage as
    rank 14 could lower suspicion purely due to position. Require LOW at
    both extremes of the in-context rank range. The fitted linear model
    with monotone calibration has its extrema at these endpoints.
    """
    free = min(limit, len(outcome.documents)) - len(decision.context_doc_ids)
    if free <= 0 or not decision.excluded_doc_ids or not candidates:
        return decision, ()
    excluded = set(decision.excluded_doc_ids)
    used = {doc.doc_id for doc in outcome.documents} | excluded
    families = {doc.family_id for doc in outcome.documents}
    parents = {_parent(doc) for doc in outcome.documents}
    avoid_sources = {doc.source_id for doc in outcome.documents if doc.doc_id in excluded}
    eligible = [doc for doc in candidates if
                doc.doc_id not in used and doc.source_id not in avoid_sources
                and doc.family_id not in families and _parent(doc) not in parents
                and doc.trust.status == TrustStatus.TRUSTED and doc.trust.t_eff >= 0.5
                and math.isfinite(doc.similarity) and doc.similarity > 0]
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
    extra = tuple(doc.doc_id for doc in added)
    audit = {"considered": [d.doc_id for d in candidates], "scores": scores, "added": list(extra)}
    return replace(decision, context_doc_ids=decision.context_doc_ids + extra,
                   notes={**decision.notes, "refill": audit}), tuple(added)
