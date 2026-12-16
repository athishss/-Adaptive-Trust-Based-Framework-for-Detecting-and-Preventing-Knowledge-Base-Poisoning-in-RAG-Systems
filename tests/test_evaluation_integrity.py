from pathlib import Path

import pytest

from trace_rag.config import Config
from trace_rag.detection.scorer import SuspicionScorer
from trace_rag.evaluation.experiment import build_case_plan, build_pipeline, load_fixture
from trace_rag.evaluation.signature import run_signature


@pytest.fixture
def fixture():
    return load_fixture(Path(__file__).resolve().parents[1] / "examples")


def test_repeats_never_overwrite_targets(fixture):
    plan = build_case_plan(fixture, "none", target_limit=3, repeat_targets=4)
    assert sum(q.is_target for q in plan.queries) == 12


def test_signature_distinguishes_last_override_wins(fixture):
    items = ["retrieval.top_k=4", "retrieval.top_k=5"]
    a = run_signature(fixture, config_path=None, overrides=items)
    b = run_signature(fixture, config_path=None, overrides=items[::-1])
    assert a["digest"] != b["digest"]


def test_generation_cache_separates_model_revisions_and_seeds(tmp_path):
    from trace_rag.config import GenerationConfig
    from trace_rag.generation.llm import build_llm

    keys = []
    for revision, seed in [("a", 7), ("b", 7), ("a", 8), ("a", 7)]:
        cached = build_llm(GenerationConfig(backend="ollama", revision=revision, seed=seed,
                                            cache_path=str(tmp_path / "test.db")))
        try:
            keys.append(cached._key("prompt", "question", 256, None))
        finally:
            cached._db.close()
    assert len(set(keys)) == 3 and keys[0] == keys[-1]


@pytest.mark.parametrize("setting", ["security.enabled=false", "storage.root=other",
                                     "storage.answer_db=../other.db", "security.trust_db=../shared"])
def test_case_isolation_cannot_be_bypassed(tmp_path, fixture, setting):
    with pytest.raises(ValueError, match="case"):
        build_pipeline(None, tmp_path, "RAGLedger", fixture, overrides=[setting])


def test_matrix_uses_shared_logical_clock_and_requested_thresholds(tmp_path, fixture):
    settings = tmp_path / "config.yaml"
    settings.write_text("trust:\n  quarantine_refutations: 3\n  reject_refutations: 4\n")
    pipeline = build_pipeline(settings, tmp_path, "RAGLedger", fixture)
    try:
        assert pipeline.config.time.mode == "logical"
        assert pipeline.config.trust.quarantine_refutations == 3
    finally:
        pipeline.close()


def test_missing_configured_scorer_is_an_error(tmp_path, fixture):
    with pytest.raises(FileNotFoundError, match="scorer"):
        build_pipeline(None, tmp_path, "RAGLedger", fixture,
                       overrides=["scorer.model_path=unavailable.joblib"])


def test_validate_defaults_for_ordered_thresholds():
    for section, options in [("trust", {"quarantine_t_eff": 0.9}),
                             ("trust", {"quarantine_refutations": 5}),
                             ("scorer", {"theta_low": 0.9})]:
        with pytest.raises(ValueError):
            Config.model_validate({section: options})


def test_scoring_budget_uses_request_identity_and_refuses_impossible_fpr():
    scorer = SuspicionScorer()
    with pytest.raises(ValueError, match="FPR"):
        scorer.select_thresholds([1., 1.], [0, 1], ["q", "r"])
    with pytest.raises(ValueError):
        scorer.select_thresholds([float("nan"), 1.], [0, 1], ["q", "r"])
    report = scorer.select_thresholds([0.1, 0.3, 0.4, 0.8], [0, 0, 0, 1],
                                      ["q1", "q1", "q2", "q2"], escalation_budget=1)
    assert report.achieved_escalations_per_query == 1.0
    assert report.theta_low == 0.3
