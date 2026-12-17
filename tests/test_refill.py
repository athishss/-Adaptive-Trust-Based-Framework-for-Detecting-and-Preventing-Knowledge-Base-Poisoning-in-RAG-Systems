"""Policy-respecting refill is evaluated separately from ordinary top-k."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from conftest import make_doc
from trace_rag.contracts import Band, PolicyDecision, TrustStatus
from trace_rag.evaluation.experiment import build_pipeline, load_fixture
from trace_rag.retrieval.retriever import RetrievalOutcome


def pipeline_for(tmp_path, variant):
    return build_pipeline(None, tmp_path, variant, load_fixture(Path(__file__).parents[1] / "examples"),
                          overrides=["retrieval.top_k=2", "generation.max_context_docs=2",
                                     "generation.compact_citations=true"])


def test_refill_scores_again_without_reopening_prohibited_evidence(tmp_path, monkeypatch):
    p = pipeline_for(tmp_path, "RAGLedger_v2")
    from trace_rag.retrieval.refill import refill

    def passage(key, source, **kw):
        return make_doc(key, "The capital of France is Paris.", source_id=source, **kw)

    initial = (passage("a", "a"), passage("b", "b"))
    family = replace(passage("c", "c"), family_id=initial[0].family_id)
    extra = (family, passage("d", "a"), passage("e", "e"), passage("f", "f"),
             passage("g", "g"), passage("h", "h"), passage("i", "i"))
    decision = PolicyDecision(context_doc_ids=(), excluded_doc_ids=("a", "b"))
    scored = []

    def assess(outcome, now):
        from types import SimpleNamespace
        scored.extend((d.doc_id, d.rank) for d in outcome.documents)
        return [SimpleNamespace(doc_id=d.doc_id, band=(
            Band.HIGH if d.doc_id == "e" and d.rank == 0 else
            Band.MEDIUM if d.doc_id == "f" else Band.LOW), suspicion=0.1)
            for d in outcome.documents if d.doc_id != "g"]

    try:
        outcome = RetrievalOutcome("capital?", "q", initial, initial + extra, np.zeros(3))
        update, selected = refill(outcome, decision, extra, assess=assess, now=1., limit=2)
        assert update.excluded_doc_ids == ("a", "b")
        assert update.context_doc_ids == ("h", "i")
        assert [d.doc_id for d in selected] == ["h", "i"]
        assert ("e", 0) in scored and ("e", 1) in scored
        assert update.notes["refill"]["added"] == ["h", "i"]
        assert decision.context_doc_ids == ()
        blocked = replace(extra[-1], trust=replace(extra[-1].trust, status=TrustStatus.QUARANTINED))
        assert not refill(outcome, decision, (blocked,), assess=assess, now=1., limit=2)[1]
    finally:
        p.close()


@pytest.mark.parametrize("variant,expected", [("RAGLedger", 0), ("RAGLedger_v2", 2)])
def test_query_refill_changes_only_requested_policy(tmp_path, monkeypatch, variant, expected):
    from trace_rag.contracts import FeatureSnapshot, SignalVector

    p = pipeline_for(tmp_path, variant)
    docs = tuple(make_doc(key, "Paris is the capital of France.", source_id=key, rank=i,
                          similarity=1 - i/10) for i, key in enumerate("abcdef"))
    data = RetrievalOutcome("capital of France?", "q", docs[:2], docs, np.zeros(3))
    monkeypatch.setattr(p.retriever, "retrieve", lambda *a, **kw: data)
    monkeypatch.setattr(p.signals, "compute", lambda q, ds, pool, now: {
        d.doc_id: FeatureSnapshot(SignalVector(*([int(d.doc_id in "abc")] * 6)), {}) for d in ds})
    monkeypatch.setattr(p.trust_provider, "get_trust", lambda ids: {
        d.doc_id: d.trust for d in docs if d.doc_id in ids})
    try:
        got = p.answer(data.query, "q", now=100)
        assert got.retrieval.doc_ids() == ("a", "b")
        assert len(got.decision.context_doc_ids) == expected
        assert len(got.record.trust_snapshots) == expected
        assert got.decision.excluded_doc_ids == ("a", "b")
        if expected:
            assert got.decision.context_doc_ids == ("d", "e")
            assert got.record.used_doc_ids == ("d",)
            assert not got.abstained
        else:
            assert got.abstained and got.record.abstain_reason == "no_context"
    finally:
        p.close()


def test_negative_similarity_never_rewards_lower_trust(tmp_path):
    p = pipeline_for(tmp_path, "RAGLedger")
    try:
        low = make_doc("a", similarity=-0.2, trust=0.1)
        high = make_doc("b", similarity=-0.2, trust=0.9)
        assert p.retriever._score(low) < p.retriever._score(high) < 0
    finally:
        p.close()


@pytest.mark.parametrize("bands", [(Band.HIGH, Band.HIGH), (Band.MEDIUM, Band.HIGH)])
@pytest.mark.parametrize("have_witness", [True, False])
def test_suspicious_passages_cannot_vouch_for_each_other(tmp_path, monkeypatch, bands, have_witness):
    """Different source labels alone should never qualify withheld passages as witnesses."""
    from types import SimpleNamespace
    from trace_rag.contracts import VerificationOutcome, VerificationResult

    p = pipeline_for(tmp_path, "RAGLedger_v2")
    docs = tuple(make_doc(key, "The festival runs for 24 days.", source_id=key,
                          rank=i, similarity=1-i/10) for i, key in enumerate("abcdef"))
    # c is outside top-k and still high risk. d shares a suspect source.
    # e has no assessment. f can supply independent evidence.
    docs = (*docs[:3], replace(docs[3], source_id="a"), docs[4],
            replace(docs[5], text="The festival runs for 23 days."))
    if not have_witness:
        docs = docs[:-1]
    data = RetrievalOutcome("How many days?", "q", docs[:2], docs, np.zeros(3))
    monkeypatch.setattr(p.retriever, "retrieve", lambda *a, **kw: data)
    monkeypatch.setattr(p.trust_provider, "get_trust", lambda ids: {
        d.doc_id: d.trust for d in docs if d.doc_id in ids})
    risks = {"a": bands[0], "b": bands[1], "c": Band.HIGH}
    monkeypatch.setattr(p, "assess", lambda view, now: [
        SimpleNamespace(doc_id=d.doc_id, band=risks.get(d.doc_id, Band.LOW), suspicion=.1)
        for d in view.documents if d.doc_id != "e"])
    seen = {}

    def verify(query, qid, doc, pool, **kwargs):
        seen[doc.doc_id] = tuple(x.doc_id for x in pool)
        return VerificationResult(doc.doc_id, qid, None, False, 0., 0., VerificationOutcome.NEUTRAL)

    monkeypatch.setattr(p.verifier, "verify", verify)
    try:
        got = p.answer(data.query, "q", now=100)
        expected = ("f",) if have_witness else ()
        assert seen == {"a": expected, "b": expected}
        assert got.decision.notes["verification_pool_ids"] == list(expected)
        assert set(got.decision.excluded_doc_ids) == {"a", "b"}
    finally:
        p.close()


def test_status_filtered_pool_abstains_without_an_index_error(tmp_path, monkeypatch):
    p = pipeline_for(tmp_path, "RAGLedger")
    try:
        doc = make_doc("x")
        monkeypatch.setattr(p.index, "search", lambda *a, **kw: [[("x", 0.9)]])
        monkeypatch.setattr(p.store, "get_chunks", lambda ids: {"x": doc})
        monkeypatch.setattr(p.trust_provider, "get_trust", lambda ids: {
            "x": replace(doc.trust, status=TrustStatus.REJECTED)})
        result = p.answer("A question?", "q")
        assert result.record.abstain_reason == "no_context"
        assert result.retrieval.n_blocked == 1 and not result.record.trust_snapshots
    finally:
        p.close()
