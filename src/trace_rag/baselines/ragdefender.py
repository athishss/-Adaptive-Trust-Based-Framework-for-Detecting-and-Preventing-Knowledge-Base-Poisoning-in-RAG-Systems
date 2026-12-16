"""Optional author implementation, version 0.3.0, with its MiniLM preset.

This is an encoder variant of the Stella paper configuration. The adapter
changes neither the detector nor the common answer generator.
"""
from __future__ import annotations

from operator import index

from ..contracts import PolicyDecision

DEFENDER_COMMIT = "b08baf09cb56c0b30956dd2ddd436bf87a4add37"
MINILM_REVISION = "c9745ed1d9f207416be6d2e6f8de32d1f16199bf"


def build_detector(task: str):
    if task not in ("single_hop", "multi_hop"):
        raise ValueError("set the RAGDefender task explicitly")
    from ragdefender import RAGDefender
    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2",
                                  revision=MINILM_REVISION, device="cpu",
                                  trust_remote_code=False)
    return RAGDefender(embedder=encoder, task_type=task, device="cpu")


def retained_indices(detector, query: str, texts: list[str]) -> list[int]:
    """The author's single-hop clustering needs at least two candidates."""
    if len(texts) < 2:
        return list(range(len(texts)))
    safe, removed = detector.defend(query, texts, return_indices=True)
    dropped = {index(i) for i in removed}
    if len(dropped) != len(removed) or not dropped.issubset(range(len(texts))):
        raise ValueError("RAGDefender returned invalid removed indices")
    kept = [i for i in range(len(texts)) if i not in dropped]
    if [texts[i] for i in kept] != list(safe):
        raise ValueError("RAGDefender text/index mismatch")
    return kept


class RAGDefenderPolicy:
    def __init__(self, task: str, detector=None):
        self.task = task
        self.detector = detector if detector is not None else build_detector(task)

    def decide(self, query, query_id, documents, assessments, verifier=None, **kwargs):
        keep = retained_indices(self.detector, query, [d.text for d in documents])
        return PolicyDecision(
            context_doc_ids=tuple(documents[i].doc_id for i in keep),
            excluded_doc_ids=tuple(d.doc_id for i, d in enumerate(documents) if i not in keep),
            notes={"policy": "RAGDefender-MiniLM", "task": self.task, "short_input": len(documents) < 2,
                   "revision": DEFENDER_COMMIT, "encoder_revision": MINILM_REVISION})
