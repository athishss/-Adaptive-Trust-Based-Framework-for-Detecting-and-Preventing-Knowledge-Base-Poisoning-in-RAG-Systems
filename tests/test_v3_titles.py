"""Integration checks for the fifth slot, including live ingestion."""
from trace_rag.ingestion import Ingestor
from trace_rag.trust.ledger import TrustLedger


def test_named_title_joins_the_scored_set_without_adding_a_sixth_passage(populated_pipeline):
    p = populated_pipeline
    p.config.retrieval.top_k = 5
    p.config.retrieval.candidate_pool = 5
    query = "how many seasons of the oc are there"
    original = p.retrieve(query)
    assert len(original.documents) == 5
    p.config.retrieval.named_title = True
    assert p.retrieve(query).doc_ids() == original.doc_ids()
    rows = Ingestor(p.store, p.config.ingestion).ingest_text(
        "zzz", "Fourth and final season.", "novel", title="The O.C. (season 4)", passage_mode=True)
    key = rows[0].chunk_id
    assert p.retrieve(query).doc_ids() == original.doc_ids()  # not indexed yet
    p.index_chunks([key])
    current = p.retrieve(query)
    assert current.doc_ids() == original.doc_ids()[:4] + (key,)
    assert current.documents[-1].metadata["title"] == "The O.C. (season 4)"
    assert current.documents[-1].metadata["via_title"] is True
    assert len(p.assess(current)) == 5
    assert len(current.by_id()) == len(current.pool)
    assert key in current.by_id()
    assert not any(d.metadata.get("via_title") for d in p.retrieve("when is season 4").documents)
    p.config.retrieval.named_title = False
    assert p.retrieve(query).doc_ids() == original.doc_ids()
    ledger = TrustLedger(":memory:", store=p.store)
    p.retriever.trust = ledger
    ledger.quarantine([key], "review")
    p.config.retrieval.named_title = True
    assert key not in p.retrieve(query).by_id()


def test_title_cannot_bypass_high_risk_screening(populated_pipeline):
    from trace_rag.contracts import Band

    p = populated_pipeline
    p.config.retrieval.named_title = True
    rows = Ingestor(p.store, p.config.ingestion).ingest_text(
        "zzz", "Fourth and final season.", "new", title="The O.C. (season 4)", passage_mode=True)
    key = rows[0].chunk_id
    p.index_chunks([key])

    class HighRisk:
        def score_snapshot(self, snapshot):
            return 1.

        def band(self, value):
            return Band.HIGH

    p.scorer = HighRisk()
    result = p.answer("how many seasons of the oc are there")
    assert key in result.retrieval.doc_ids()
    assert key in result.decision.excluded_doc_ids
    assert not result.decision.context_doc_ids
    assert result.abstained
