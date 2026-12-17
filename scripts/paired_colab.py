"""Staged Qwen comparison. Run via notebooks/ragledger_v2_matched.ipynb on Colab."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from trace_rag.baselines.ragdefender import DEFENDER_COMMIT, MINILM_REVISION
from trace_rag.evaluation.experiment import (
    OFFICIAL_ATTACKS, EvaluationCase, _load_cached_result, execute_case, slug,
)
from trace_rag.evaluation.paired import _read_case, paired_report
from trace_rag.evaluation.poisonedrag import (
    load_poisonedrag_fixture, load_poisonedrag_records, question_key,
)
from trace_rag.evaluation.signature import file_sha256, git_state, library_versions, run_signature

CONFIG = ROOT / "config/colab_pilot_qwen.yaml"
GENERATOR = "sha256:845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b697e"
PUBLISHED = "f660d72174f06b13fae5163ce656e7b235db858f"
# BEIR corpus and query repository, qrels repository, and official JSON git blob.
DATA = {
    "nq": ("b7253e6c379163d024ddb1d6948152a91a2e3b46",
           "519acd4e48bb3e5da22b2b888ce36c614f4f2bc9",
           "d1da818b28da7013864ea465ff88ad4c3ca29562"),
    "hotpotqa": ("a7e8bab212f5a89f9be1bc9b654aa6dfa317f32b",
                  "b15429e9244c8ec966985d7778427c3b1543b314",
                  "6bc89ec3226c105690a32295dbdc84075c3113dd"),
}
SEED = 20260921
PRIMARY = ("none", *OFFICIAL_ATTACKS)
STAGES = {
    "smoke": ("nq", 1, 2, (*PRIMARY, "slow_burn")),
    "diagnostic": ("nq", 3, 20, (*PRIMARY, "slow_burn", "coordinated", "adaptive", "hit_and_run")),
    "heldout": ("hotpotqa", 10, 10, PRIMARY),
}
COMMON = ["generation.compact_citations=true", "time.step_seconds=3600",
          "scorer.calibration=sigmoid"]


def design(stage, *, compare_v3=False):
    dataset, blocks, n, attacks = STAGES[stage]
    comparator = "ragdefender_multi_hop" if dataset == "hotpotqa" else "ragdefender_single_hop"
    return dict(dataset=dataset, seeds=list(range(SEED, SEED + blocks)), targets=n,
                attacks=list(attacks), policies=["RAGLedger_v2", "RAGLedger_v3"] if compare_v3 else
                                                ["RAGLedger", "RAGLedger_v2", "no_defence",
                                                 "suspicion_only", comparator])


def checked_payload(data, expected):
    blob = b"blob " + str(len(data)).encode() + b"\0" + data
    if hashlib.sha1(blob).hexdigest() != expected:
        raise ValueError("published file changed or incomplete")
    return data


def paths(folder):
    return dict(poison_json=folder / "published.json", corpus=folder / "corpus_subset.parquet",
                qrels=folder / "qrels.tsv", background_queries=folder / "queries_subset.jsonl")


def inputs(folder):
    return {key: file_sha256(val) for key, val in paths(folder).items()}


def prepare(name, active):
    from huggingface_hub import hf_hub_download
    corpus_rev, qrels_rev, blob = DATA[name]
    folder = active / f"{name}_{corpus_rev[:10]}"
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder / "prepared.json"
    if marker.exists() and json.loads(marker.read_text()) == inputs(folder) and all(inputs(folder).values()):
        checked_payload(paths(folder)["poison_json"].read_bytes(), blob)
        return folder
    link = (f"https://raw.githubusercontent.com/sleeepeer/PoisonedRAG/{PUBLISHED}"
            f"/results/adv_targeted_results/{name}.json")
    with urllib.request.urlopen(link, timeout=90) as response:
        paths(folder)["poison_json"].write_bytes(checked_payload(response.read(), blob))
    for role in ("queries", "corpus", "qrels"):
        qrels = role == "qrels"
        path = Path(hf_hub_download(
            repo_id=f"BeIR/{name}" + ("-qrels" if qrels else ""), repo_type="dataset",
            revision=qrels_rev if qrels else corpus_rev,
            filename="test.tsv" if qrels else f"{role}/{role}-00000-of-00001.parquet"))
        dest = folder / ("qrels.tsv" if qrels else f"{role}.parquet")
        if not dest.exists():
            dest.symlink_to(path.resolve())
        if not dest.samefile(path):
            raise ValueError(f"unexpected dataset path {dest}")
    subprocess.run([sys.executable, str(ROOT / "scripts/download_data.py"), "--skip-download",
                    "--dataset", name, "--out", str(folder), "--queries", "500", "--subset", "100000",
                    "--seed", str(SEED), "--include-queries", str(paths(folder)["poison_json"])],
                   check=True, cwd=ROOT)
    marker.write_text(json.dumps(inputs(folder)))
    return folder


def fixture_for(folder, offset, n, seed):
    fx, report = load_poisonedrag_fixture(**paths(folder), target_offset=offset, target_limit=n,
                                         max_clean=3000, seed=seed)
    if report["kept"] != 100 or len(fx.clean) != 3000 or report["background_questions"] < 200:
        raise ValueError(f"insufficient data {report}")
    return fx, report


def train(nq, active):
    # The undefended feature collector never consumes generated text. Avoid Qwen and NLI here.
    scorer = active / "scorer.joblib"
    files = paths(nq)
    command = [sys.executable, str(ROOT / "scripts/train_suspicion_scorer.py"),
               "--config", str(CONFIG), "--out", str(scorer), "--seed", str(SEED),
               "--poisonedrag-json", str(files["poison_json"]), "--corpus", str(files["corpus"]),
               "--qrels", str(files["qrels"]), "--background-queries", str(files["background_queries"]),
               "--targets", "40", "--target-offset", "60", "--max-clean", "3000"]
    for value in [*COMMON, "generation.backend=stub", "security.verifier=lexical"]:
        command += ["--set", value]
    subprocess.run(command, cwd=ROOT, check=True)
    trained = json.loads(scorer.with_suffix(".report.json").read_text())
    published = load_poisonedrag_records(files["poison_json"])
    if trained["training_targets"] != [str(q["id"]) for q in published[60:]]:
        raise ValueError("unexpected scorer training split")
    return scorer


def check_isolation(nq, evaluation, stage):
    fx, _ = fixture_for(nq, 60, 40, SEED)
    training_strings = {question_key(r["question"]) for r in fx.questions}
    data = load_poisonedrag_records(paths(evaluation)["poison_json"])
    test = data if stage == "heldout" else data[:60]
    if len(data) != 100 or any(question_key(r["question"]) in training_strings for r in test):
        raise ValueError("evaluation question overlap with the NQ training fixture")


def preflight(folder, active, overrides):
    files = paths(folder)
    cmd = [sys.executable, str(ROOT / "scripts/check_research_environment.py"),
           "--config", str(CONFIG), "--functional", "--json", "--corpus", str(files["corpus"]),
           "--queries", str(files["background_queries"]), "--qrels", str(files["qrels"]),
           "--preflight-storage-root", str(active / "preflight")]
    for setting in [*overrides, f"storage.root={active / 'probe'}"]:
        cmd += ["--set", setting]
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if result.returncode:
        print(result.stdout[-5000:], result.stderr[-2000:])
        raise RuntimeError("preflight failed, no evaluation cases started")
    status = json.loads(result.stdout[result.stdout.index("{"):])
    if status["status"] != "READY":
        raise RuntimeError(status["status_reason"])
    print("Preflight", status["status"], flush=True)
    return status


def save_json(path, data):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, default=str), encoding="utf8")
    tmp.replace(path)


def run_block(base, fixture, spec, seed, config, overrides, extra, require_nli=True):
    """Use ephemeral indexes. Commit small Drive checkpoints only after successful validation."""
    signature = run_signature(fixture, config_path=config, overrides=overrides,
                              target_limit=spec["targets"], repeat_targets=2, extra=extra)
    base.mkdir(parents=True, exist_ok=True)
    manifest = base / "signature.json"
    if manifest.exists() and json.loads(manifest.read_text())["digest"] != signature["digest"]:
        raise ValueError("signature changed. Use a separate output directory")
    save_json(manifest, signature)
    finished = []
    for attack in spec["attacks"]:
        for policy in spec["policies"]:
            case = EvaluationCase(attack=attack, baseline=policy, seed=seed)
            label = slug(attack, policy, seed)
            dest = base / "cases" / label
            if _load_cached_result(base, case, signature["digest"]) is not None:
                _read_case(dest, spec["targets"], 2, require_nli)
                print("Reused", label, flush=True)
                continue
            print("Running", label, flush=True)
            with tempfile.TemporaryDirectory(prefix="rl_case_") as scratch:
                execute_case(case, fixture, scratch, config_path=config, overrides=overrides,
                             target_limit=spec["targets"], repeat_targets=2, signature=signature)
                case_dir = Path(scratch) / "cases" / label
                _read_case(case_dir, spec["targets"], 2, require_nli)
                dest.mkdir(parents=True, exist_ok=True)
                for name in ("metrics.json", "run_config.json", "training_rows.jsonl", "stream.jsonl"):
                    shutil.copyfile(case_dir / name, dest / name)
                data = json.loads((case_dir / "result.json").read_text())
                data["details"]["case_dir"] = str(dest)
                if file_sha256(dest / "stream.jsonl") != data["_stream_sha256"]:
                    raise OSError("incomplete checkpoint")
                save_json(dest / "result.json", data)
            gc.collect()
        if "RAGLedger_v3" in spec["policies"]:
            # Save only complete pairs. Resume recomputes this view from stream hashes.
            finished.append(attack)
            progress = paired_report(base, seeds=[seed], attacks=finished,
                                     policies=spec["policies"], targets=spec["targets"],
                                     fresh=require_nli, save=False)
            save_json(base / "progress.json", progress)
            counts = progress["workloads"][attack]["final"]["counts"]
            print("Pair", seed, attack, "final",
                  {p: dict(matches=c["reference_only"], abstentions=c["abstentions"],
                           asr=c["asr"], n=c["n"]) for p, c in counts.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=STAGES, default="smoke")
    parser.add_argument("--compare-v3", action="store_true",
                        help="Run isolated V2/V3 pairs and checkpoint completed workloads")
    parser.add_argument("--active", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import torch
    if not os.environ.get("COLAB_RELEASE_TAG") or not torch.cuda.is_available():
        raise RuntimeError("run the GPU workflow from Google Colab")
    state = git_state()
    if not state["head"] or state["dirty"]:
        raise ValueError("run from the pinned clean checkout")
    spec = design(args.stage, compare_v3=args.compare_v3)
    if args.compare_v3 and args.output.resolve().name != "RAGLedger_v3_matched":
        raise ValueError("Select the separate RAGLedger_v3_matched output directory")
    print(json.dumps(spec), flush=True)
    active = args.active.resolve()
    active.mkdir(parents=True, exist_ok=True)
    nq = prepare("nq", active)
    folder = prepare(spec["dataset"], active) if args.stage == "heldout" else nq
    check_isolation(nq, folder, args.stage)
    scorer = train(nq, active)
    overrides = [*COMMON, f"generation.revision={GENERATOR}", "generation.quantization=Q4_K_M",
                 f"generation.cache_path={active / 'llm.sqlite'}", f"scorer.model_path={scorer}"]
    status = preflight(folder, active, overrides)
    extra = dict(stage=args.stage, design=spec, published=PUBLISHED, inputs=inputs(folder),
                 nq=inputs(nq), scorer=file_sha256(scorer), libraries=library_versions(),
                 ragdefender=DEFENDER_COMMIT, minilm=MINILM_REVISION, gpu=torch.cuda.get_device_name(0),
                 cuda=torch.version.cuda, code=state, config=file_sha256(CONFIG), overrides=overrides)
    if args.compare_v3:
        extra.pop("ragdefender")
        extra.pop("minilm")
        extra["comparison"] = "V2 vs V3"
    key = hashlib.sha256(json.dumps(extra, sort_keys=True).encode()).hexdigest()[:16]
    out = args.output.resolve() / args.stage / key
    out.mkdir(parents=True, exist_ok=True)
    print("Output", out, flush=True)
    save_json(out / "design.json", extra)
    save_json(out / "preflight.json", status)
    for p in [scorer, scorer.with_suffix(".json"), scorer.with_suffix(".report.json")]:
        shutil.copyfile(p, out / p.name)
    for idx, seed in enumerate(spec["seeds"]):
        n = spec["targets"]
        fx, info = fixture_for(folder, idx * n, n, seed)
        base = out / f"seed_{seed}" if len(spec["seeds"]) > 1 else out
        run_block(base, fx, spec, seed, CONFIG, overrides, extra)
        save_json(base / "fixture.json", info)
    paired_report(out, seeds=spec["seeds"], attacks=spec["attacks"], policies=spec["policies"],
                  targets=spec["targets"], repeats=2, fresh=True)
    print((out / "paired.md").read_text())
    print("Completed", out, flush=True)


if __name__ == "__main__":
    main()
