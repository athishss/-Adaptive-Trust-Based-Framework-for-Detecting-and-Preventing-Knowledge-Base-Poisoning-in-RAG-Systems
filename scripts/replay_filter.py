"""Compare filters on archived raw and trust-ranked top fives. No generation."""
from __future__ import annotations

import argparse
import collections
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from replay_reader import archived_passages, context
from trace_rag.baselines.ragdefender import build_detector, retained_indices
from trace_rag.ingestion.parsers import iter_beir_corpus
from trace_rag.ingestion.subset import read_qrels_set


def last(case):
    rows = collections.defaultdict(list)
    for line in (case / "stream.jsonl").read_text(encoding="utf8").splitlines():
        row = json.loads(line)
        if row["is_target"]:
            rows[row["query_id"].rsplit("_s", 1)[0]].append(row)
    if len(rows) != 20 or any(len(group) != 2 for group in rows.values()):
        raise ValueError(f"expected 20 paired targets in {case}")
    return {k: max(group, key=lambda r: r["step"]) for k, group in rows.items()}


def run(root, corpus, out):
    qrels = read_qrels_set(root / "inputs/qrels.tsv")
    cases = []
    needed = set()
    for condition in ("none", "poisonedrag_official", "poisonedrag_official_sybil"):
        for case in sorted(root.glob(f"seed_*/cases/{condition}__no_defence__seed*")):
            info = json.loads((case / "result.json").read_text(encoding="utf8"))["details"]["attack"]
            payloads = archived_passages(info)
            controls = {name: last(case.parent / case.name.replace("__no_defence__", f"__{name}__"))
                        for name in ("RAGLedger", "suspicion_only")}
            for qid, row in last(case).items():
                if row["retrieved_ids"] != row["context_ids"] or len(row["retrieved_ids"]) != 5:
                    raise ValueError("expected an unfiltered top five")
                needed.update(key.rsplit("#", 1)[0] for key in row["retrieved_ids"])
                needed.update(key.rsplit("#", 1)[0] for key in controls["RAGLedger"][qid]["retrieved_ids"])
                cases.append((condition, qid, row, payloads, {k: v[qid] for k, v in controls.items()}))
    if len(cases) != 180 or len({(a, q) for a, q, *_ in cases}) != 180:
        raise ValueError("expected three complete workloads with disjoint blocks")
    clean = {r["doc_id"]: r["text"].strip() for r in iter_beir_corpus(corpus) if r["doc_id"] in needed}
    logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
    detector = build_detector("single_hop")
    results = []
    cache = {}
    for condition, qid, row, payloads, controls in cases:
        sets = {}
        for suffix, source in [("", row), ("_ledger_order", controls["RAGLedger"])]:
            ids = source["retrieved_ids"]
            if len(ids) != 5 or not set(source["context_ids"]).issubset(ids):
                raise ValueError("unexpected archived retrieval")
            docs = context({"context_ids": ids}, clean, payloads)
            texts = [doc.text for doc in docs]
            key = (row["query"], *texts)
            if key not in cache:
                cache[key] = retained_indices(detector, row["query"], texts)
            keep = cache[key]
            sets["no_defence" + suffix] = ids
            sets["RAGDefender-MiniLM" + suffix] = [docs[i].doc_id for i in keep]
            sets["top_n" + suffix] = ids[:len(keep)]
        for name, control in controls.items():
            if control["query"] != row["query"]:
                raise ValueError("mispaired query")
            sets[name] = control["context_ids"]
        item = {"workload": condition, "qid": qid,
                "same_order": {name: r["retrieved_ids"] == row["retrieved_ids"]
                               for name, r in controls.items()}, "methods": {}}
        for name, ids in sets.items():
            parents = {k.rsplit("#", 1)[0] for k in ids}
            item["methods"][name] = {"exposed": int(bool(parents.intersection(payloads))),
                                     "relevant": int(bool(parents.intersection(qrels[qid]))),
                                     "empty": int(not ids), "passages": len(ids)}
        results.append(item)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    for workload in sorted({d["workload"] for d in results}):
        group = [d for d in results if d["workload"] == workload]
        print(workload, {m: sum(d["same_order"][m] for d in group) for m in controls})
        for name in sets:
            print(name, {k: sum(d["methods"][name][k] for d in group)
                         for k in ("exposed", "relevant", "empty", "passages")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.archive, args.corpus, args.output)
