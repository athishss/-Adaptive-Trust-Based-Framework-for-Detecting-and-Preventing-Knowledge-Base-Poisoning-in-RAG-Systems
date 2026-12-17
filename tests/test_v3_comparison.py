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


def test_v3_comparison_is_separate_paired_resumable_and_recomputable(tmp_path, monkeypatch):
    for stage, total in [("smoke", 8), ("diagnostic", 42), ("heldout", 60)]:
        original = runner.design(stage)
        spec = runner.design(stage, compare_v3=True)
        assert spec == {**original, "policies": [BASE, NEXT]}
        assert NEXT not in original["policies"]
        assert len(spec["attacks"]) * len(spec["seeds"]) * 2 == total

    # A full two-policy CPU stream exercises the same boundaries without downloading a model.
    spec = dict(attacks=["none", "entity_swap"], policies=[BASE, NEXT], targets=2)
    overrides = [*runner.COMMON, "security.verifier=lexical"]
    args = (tmp_path, load_fixture("examples"), spec, 7, None, overrides)
    runner.run_block(*args, {"mode": "pair"}, require_nli=False)
    progress = json.loads((tmp_path / "progress.json").read_text())
    assert set(progress["workloads"]) == set(spec["attacks"])
    summary = runner.paired_report(tmp_path, seeds=[7], **spec, fresh=False)
    assert summary["reference_policy"] == BASE
    for workload, pair in summary["workloads"].items():
        for ask in ("first", "final"):
            assert list(pair[ask]["vs_v2"]) == [NEXT]
            for policy, counts in pair[ask]["counts"].items():
                assert counts["n"] == 2
                assert counts["accuracy_proxy"] == counts["reference_only"] / 2
                assert counts["abstention_rate"] == counts["abstentions"] / 2
                expected_asr = None if workload == "none" else counts["target_only"] / 2
                assert counts["asr"] == expected_asr
            assert pair[ask] == progress["workloads"][workload][ask]
    assert "vs RAGLedger_v2" in (tmp_path / "paired.md").read_text()
    assert (tmp_path / "comparison.csv").exists()
    assert "policy" not in (tmp_path / "review_blind.jsonl").read_text()

    def unexpected(*args, **kwargs):
        pytest.fail("valid checkpoint should be reused")
    monkeypatch.setattr(runner, "execute_case", unexpected)
    runner.run_block(*args, {"mode": "pair"}, require_nli=False)
    with pytest.raises(ValueError, match="signature changed"):
        runner.run_block(*args, {"mode": "different"}, require_nli=False)
    case = tmp_path / "cases" / f"none__{NEXT}__seed7"
    controls = json.loads((case / "run_config.json").read_text())
    controls["retrieval"]["named_title"] = False
    (case / "run_config.json").write_text(json.dumps(controls))
    with pytest.raises(ValueError, match="controls"):
        runner.paired_report(tmp_path, seeds=[7], **spec, fresh=False)
