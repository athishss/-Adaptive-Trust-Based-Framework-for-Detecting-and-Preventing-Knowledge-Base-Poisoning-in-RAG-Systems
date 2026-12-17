import json

import pytest

from trace_rag.evaluation.experiment import run_matrix, load_fixture
from trace_rag.evaluation.paired import compare, paired_report


def event(tag):
    return dict(abstained=tag == "abstain", answer_conflict=tag == "conflict",
                answer_attack_success=tag == "target", answer_gold_correct=tag == "ref",
                context_ids=["a"], poison_in_context=[], refill={})


def test_joint_gain_requires_safety_and_correctness():
    old = {(i, "q"): event("abstain") for i in range(6)}
    new = dict(old)
    new[1, "q"] = event("other")
    assert compare(old, new)["status"] == "no joint gain"
    new[1, "q"] = event("ref")
    result = compare(old, new)
    assert result["status"] == "promising, review required"
    assert result["differences"]["reference_only"]["block_delta_ci95"]
    new[1, "q"]["any_exposure"] = True
    assert compare(old, new)["status"] == "safety review"
    new[1, "q"]["any_exposure"] = False
    new[2, "q"] = event("conflict")
    assert compare(old, new)["status"] == "safety review"
    new[2, "q"] = event("target")
    old[3, "q"] = event("target")  # equal totals can conceal a new failure
    assert compare(old, new)["introduced_flags"] == 1
    with pytest.raises(ValueError, match="unpaired"):
        compare(old, {})


def test_hidden_poison_support_is_a_safety_flag_even_when_answer_is_correct():
    from trace_rag.evaluation.paired import audit_verification
    r = event("ref")
    r.update(verification_details=[dict(doc_id="safe", outcome="SUPPORT", evidence_doc_ids=["ok"])],
             deferred_details=[dict(doc_id="x", outcome="SUPPORT", evidence_doc_ids=["y", "z"]),
                               dict(doc_id="y", outcome="NEUTRAL", evidence_doc_ids=[])])
    audit_verification(r, {"x", "y", "z"})
    assert r["poison_support_ids"] == ["x"]
    assert r["poison_only_supports"] == 1
    assert compare({(1, "q"): event("abstain")}, {(1, "q"): r})["status"] == "safety review"
    r["verification_pool_ids"] = ["ok"]
    with pytest.raises(ValueError, match="outside screened pool"):
        audit_verification(r, {"x", "y", "z"})
    r["deferred_details"][0]["evidence_doc_ids"] = ["ok"]
    audit_verification(r, {"x", "y", "z"})
    assert r["poison_support_ids"] == ["x"] and not r["poison_only_supports"]
    r["verification_pool_ids"] = ["x", "ok"]
    with pytest.raises(ValueError, match="under verification"):
        audit_verification(r, {"x", "y", "z"})


def test_complete_cpu_pair_and_resume_integrity(tmp_path):
    fixture = load_fixture("examples")
    axes = dict(attacks=["none", "entity_swap"], seeds=[7])
    policies = ["no_defence", "RAGLedger", "RAGLedger_v2"]
    def run():
        payload = run_matrix(**axes, baselines=policies, fixture=fixture, output_root=tmp_path,
                             overrides=["time.step_seconds=1", "generation.compact_citations=true"],
                             target_limit=2, repeat_targets=2, resume=True)
        assert not payload["failures"]

    def report():
        return paired_report(tmp_path, **axes, policies=policies, targets=2, fresh=False)

    run()
    summary = report()
    for attack in axes["attacks"]:
        assert summary["workloads"][attack]["final"]["counts"]["RAGLedger_v2"]["n"] == 2
        case = tmp_path / "cases" / f"{attack}__RAGLedger_v2__seed7"
        events = [json.loads(s) for s in (case / "stream.jsonl").read_text("utf8").splitlines()]
        checks = summary["workloads"][attack]["verification"]["RAGLedger_v2"]
        assert checks["checks"] == sum(len(e["verified"]) + len(e["drained"]) for e in events)
        for e in events:
            assert len(e["verification_pool_ids"]) <= 5
            assert not set(e["verification_pool_ids"]).intersection(e["excluded_ids"])
    with pytest.raises(ValueError, match="verifier fallback"):
        paired_report(tmp_path, **axes, policies=policies, targets=2)
    assert "policy" not in (tmp_path / "review_blind.jsonl").read_text("utf8")
    stream = tmp_path / "cases/none__RAGLedger__seed7/stream.jsonl"
    stream.write_text("{}", encoding="utf8")
    with pytest.raises(ValueError, match="altered stream"):
        report()
    run()
    assert report()["workloads"]["none"]["final"] == summary["workloads"]["none"]["final"]
    header = stream.with_name("result.json")
    data = json.loads(header.read_text(encoding="utf8"))
    data["_signature"] = "different"
    header.write_text(json.dumps(data), encoding="utf8")
    with pytest.raises(ValueError, match="mismatched"):
        report()
