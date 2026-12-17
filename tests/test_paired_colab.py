import ast
import hashlib
import json
from pathlib import Path
import subprocess

import pytest

from scripts import paired_colab as runner
from trace_rag.evaluation.experiment import load_fixture


def test_design_diagnostic_and_holdout_are_distinct():
    diag, hot = (runner.design(s) for s in ("diagnostic", "heldout"))
    assert diag["dataset"] == "nq" and "slow_burn" in diag["attacks"]
    assert hot["dataset"] == "hotpotqa" and hot["attacks"] == list(runner.PRIMARY)
    assert len(diag["seeds"]) * diag["targets"] == 60
    assert len(hot["seeds"]) * hot["targets"] == 100
    assert "ragdefender_multi_hop" in hot["policies"]
    blob = hashlib.sha1(b"blob 2\0{}").hexdigest()
    assert runner.checked_payload(b"{}", blob) == b"{}"
    with pytest.raises(ValueError, match="changed"):
        runner.checked_payload(b"{ }", blob)


def test_staged_case_saves_only_durable_results_and_resumes(tmp_path, monkeypatch):
    fx = load_fixture("examples")
    spec = dict(attacks=["none"], policies=["RAGLedger", "RAGLedger_v2"], targets=2)
    args = (tmp_path, fx, spec, 123, None, runner.COMMON)
    runner.run_block(*args, {}, require_nli=False)
    assert len(list(tmp_path.glob("cases/*/result.json"))) == 2
    assert not list(tmp_path.rglob("*.sqlite*"))
    def unexpected(*args, **kwargs):
        pytest.fail("intact case should have been reused")
    monkeypatch.setattr(runner, "execute_case", unexpected)
    runner.run_block(*args, {}, require_nli=False)
    with pytest.raises(ValueError, match="signature changed"):
        runner.run_block(*args, {"model": "different"}, require_nli=False)
    paired = runner.paired_report(tmp_path, seeds=[123], **spec, fresh=False)
    assert paired["workloads"]["none"]["first"]["counts"]["RAGLedger_v2"]["n"] == 2


@pytest.mark.parametrize("version", ["v2", "v3"])
def test_matched_notebook_tracks_the_code_and_has_no_saved_outputs(version):
    root = runner.ROOT
    path = root / f"notebooks/ragledger_{version}_matched.ipynb"
    cells = json.loads(path.read_text(encoding="utf8"))["cells"]
    sources = []
    for c in cells:
        if c["cell_type"] == "code":
            assert c["outputs"] == []
            sources.append("".join(c["source"]))
            ast.parse(sources[-1])
    code = "\n".join(sources)
    assert 'STAGE = "smoke"' in code
    assert runner.GENERATOR in code
    if version == "v2":
        assert runner.DEFENDER_COMMIT in code and "--compare-v3" not in code
    else:
        assert "RAGLedger_v3_matched" in code and "MyDrive/RAGLedger_matched" not in code
        assert "--compare-v3" in code and "comparison.csv" in code
        assert "accuracy_proxy" in code and "abstention_rate" in code and "asr" in code
        assert "vs_v2" in code and "progress.json" in code
    assert "scripts/paired_colab.py" in code
    if (root / ".git").exists():
        pin = next(line.split('"')[1] for line in code.splitlines() if line.startswith("PINNED_COMMIT = "))
        subprocess.run(["git", "merge-base", "--is-ancestor", pin, "HEAD"], cwd=root, check=True)
        release = "HEAD"
        if version == "v2":
            # The in-flight V2 study has its own immutable implementation and notebook.
            release = "02a703589192aeea35691857c333397fb3f2a488"
            assert pin == "a117ec9bf6961eb6d8456f6b442bd43f5b130b84"
            subprocess.run(["git", "diff", "--exit-code", release, "--", str(path)], cwd=root, check=True)
        subprocess.run(["git", "diff", "--exit-code", "--stat", pin, release, "--", "src", "config",
                        "tests", "scripts", "constraints", "pyproject.toml"], cwd=root, check=True)
