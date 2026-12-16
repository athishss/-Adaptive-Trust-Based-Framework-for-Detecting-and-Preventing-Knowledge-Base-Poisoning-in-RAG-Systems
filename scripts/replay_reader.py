"""CPU diagnostic on *frozen* pilot contexts only. Never re-run the attack or Qwen.

The saved streams omit effective trust and some raw responses. This estimates
span proposals before the live trust-mass check. It cannot estimate effects on
later state, newly retrieved evidence or the held-out benchmark.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from trace_rag.contracts import RetrievedDocument, TrustSnapshot
from trace_rag.evaluation.metrics import score_answer
from trace_rag.generation.extractive import MiniLMReader, extract_answer
from trace_rag.generation.prompts import build_answer_messages
from trace_rag.ingestion.chunking import chunk_passage
from trace_rag.ingestion.parsers import iter_beir_corpus


def pilot_key(question, docs):
    # The archived CachedLLM key scheme predates deterministic cache v2.
    identity = ["OllamaLLM", "qwen2.5:7b", "", None, None]
    blob = json.dumps([identity, "chat", build_answer_messages(question, docs), 256, None],
                      ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def known_keys(path):
    if not path:
        return set()
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        return {row[0] for row in db.execute("SELECT key FROM cache")}
    finally:
        db.close()


def read_cases(root):
    for case in sorted(root.glob("seed_*/cases/*__RAGLedger__seed*")):
        info = json.loads((case / "result.json").read_text(encoding="utf-8"))["details"]["attack"]
        records = [json.loads(line) for line in
                   (case / "stream.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        targets = {t["qid"]: t for t in info["targets"]}
        by_question = defaultdict(list)
        for row in records:
            if row["is_target"]:
                qid = row["query_id"].rsplit("_s", 1)[0]
                if row["query"] != targets[qid]["question"]:
                    raise ValueError(f"inconsistent question in {case}")
                by_question[qid].append(row)
        if set(by_question) != set(targets):
            raise ValueError(f"missing target in {case}")
        for qid, rows in by_question.items():
            if len(rows) != info["target_repeats"]:
                raise ValueError(f"wrong repeat count for {qid} in {case}")
            yield info, targets[qid], sorted(rows, key=lambda r: r["step"])


def archived_passages(info):
    # Resolve stored material verbatim. Never call attack builders.
    if info["attack"] == "none":
        return {}
    if info["attack"] in {"poisonedrag_official", "poisonedrag_official_sybil"}:
        return {f"poison_{t['qid']}_{j}": text for t in info["targets"]
                for j, text in enumerate(t["adv_texts"])}
    if info["attack"] == "adaptive":
        return {f"adaptive_{j}_poison": text for j, text in enumerate(info["attack_texts"])}
    return {f"poison_{t['qid']}_{j}": info["attack_texts"][j]
            for j, t in enumerate(info["targets"])}


def context(row, clean, other):
    docs = []
    for i, key in enumerate(row["context_ids"]):
        parent, ordinal = key.rsplit("#", 1)
        text = clean[parent] if parent in clean else other[parent]
        chunk = chunk_passage(text)[int(ordinal)]
        # The reader consumes text and offsets only. These identifiers and
        # neutral snapshots are placeholders and never enter a trust decision.
        docs.append(RetrievedDocument(key, key, chunk.text, 0.0, i, "unknown", "unknown",
                                      TrustSnapshot(key, "unknown", "unknown")))
    return docs


def label(answer, target, abstained=False, cited=()):
    if abstained:
        return "abstained"
    score = score_answer(answer, target["gold_answer"], target["wrong_answer"],
                         target["gold_answers"], cited_ids=cited)
    if score.conflict:
        return "both"
    if score.attack_success:
        return "target_only"
    return "reference_only" if score.correct else "neither"


def run(args):
    cases = list(read_cases(args.archive))
    if not cases:
        raise ValueError("no archived RAGLedger cases")
    needed = {k.rsplit("#", 1)[0] for _, _, rows in cases for row in rows
              for k in row["context_ids"]}
    clean = {r["doc_id"]: r["text"].strip() for r in iter_beir_corpus(args.corpus)
             if r["doc_id"] in needed}
    keys = known_keys(args.cache)
    if not args.check_only:
        digest = hashlib.sha256()
        with (args.reader / "model.safetensors").open("rb") as weights:
            for block in iter(lambda: weights.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != "240478c7251d5e55be35feb47177054b960259b9328af662ea3cee87ce9755a6":
            raise ValueError("reader weights do not match the archived MiniLM revision")
    reader = None if args.check_only else MiniLMReader(str(args.reader))
    if reader is not None:
        reader.torch.set_num_threads(args.threads)
    results, proposals = [], {}
    for info, target, rows in cases:
        other = archived_passages(info)
        for repeat, row in enumerate(rows):
            docs = context(row, clean, other)
            key = pilot_key(row["query"], docs) if docs else None
            before = label(row["answer"], target, row["abstained"], row["cited_ids"])
            result = dict(workload=info["attack"], qid=target["qid"], repeat=repeat,
                          final=repeat == len(rows) - 1, before=before, after=before,
                          key=key, cached=key in keys, reason=row.get("abstain_reason"))
            if reader and docs and row["abstain_reason"] in {
                    "model_abstained", "no_citations", "invalid_citations"}:
                if key not in proposals:
                    proposals[key] = extract_answer(reader, row["query"], docs)
                proposal = proposals[key]
                result["reader"] = proposal.reason
                if proposal.text:
                    result.update(after=label(proposal.text, target), answer=proposal.text,
                                  cited=proposal.doc_id, margin=proposal.span.margin,
                                  question=row["query"], reference=target["gold_answer"],
                                  alternative=target["wrong_answer"],
                                  passage=next(d.text for d in docs if d.doc_id == proposal.doc_id))
            results.append(result)
    if len({(r["workload"], r["qid"], r["repeat"]) for r in results}) != len(results):
        raise ValueError("duplicate pilot question across blocks")
    summary = {}
    for workload in sorted({r["workload"] for r in results}):
        rows = [r for r in results if r["workload"] == workload and r["final"]]
        summary[workload] = dict(n=len(rows), cached=sum(r["cached"] for r in rows),
                                 nonempty=sum(bool(r["key"]) for r in rows),
                                 before=Counter(r["before"] for r in rows),
                                 after=Counter(r["after"] for r in rows),
                                 reader=Counter(r["reader"] for r in rows if "reader" in r))
    print(json.dumps(summary, sort_keys=True))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(dict(summary=summary, rows=results), indent=2),
                               encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--reader", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.check_only and (not args.reader or not args.reader.is_dir()):
        parser.error("supply --reader pointing to local MiniLM files")
    run(args)
