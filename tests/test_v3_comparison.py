import json

import pytest

from scripts import paired_colab as runner
from trace_rag.evaluation.experiment import build_pipeline, load_fixture

BASE, NEXT = "RAGLedger_v2", "RAGLedger_v3"


def test_only_v3_changes_the_four_controls(tmp_path):
    fixture = load_fixture("examples")
    for name in (BASE, NEXT):
        p = build_pipeline(None, tmp_path / name, name, fixture,
                           overrides=[*runner.COMMON, "security.verifier=lexical"])
        try:
            assert p.security is not None
            assert p.config.retrieval.refill_candidates == 10
            assert p.config.generation.abstain_evidence_mass == .5
            assert p.config.retrieval.top_k == p.config.generation.max_context_docs == 5
            assert p.config.security.medium_neutral_action == "exclude"
            assert p.config.generation.evidence_retry == (name == NEXT)
            assert p.config.retrieval.named_title == (name == NEXT)
            assert p.verifier.question_scoped_witnesses == (name == NEXT)
            assert p.config.trust.confirmed_source_penalties == (name == NEXT)
        finally:
            p.close()
    for override in ("generation.evidence_retry=true", "retrieval.named_title=true",
                     "security.question_scoped_witnesses=true", "trust.confirmed_source_penalties=true"):
        with pytest.raises(ValueError, match="V3"):
            build_pipeline(None, tmp_path / "bad", BASE, fixture, overrides=[override])
