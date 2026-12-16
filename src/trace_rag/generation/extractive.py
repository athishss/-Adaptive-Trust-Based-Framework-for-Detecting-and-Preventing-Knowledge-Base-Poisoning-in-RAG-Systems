"""Optional, CPU-only short-answer reader over the exact admitted passages.

The reader proposes character offsets. The caller reconstructs the text and
citation from the approved passage. Scores are raw SQuAD2 logit differences,
not calibrated probabilities of truth or evidence of source independence.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Optional, Protocol, Sequence

import numpy as np

from ..contracts import RetrievedDocument, TrustStatus
from ..utils.textnorm import normalise

READER_NAME = "deepset/minilm-uncased-squad2"
READER_REVISION = "934656cdda79824eabf503ed56e15c01ddbdbe3f"
MAX_EVIDENCE_CHARS = 1200


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    margin: float


class SpanReader(Protocol):
    def predict(self, question: str, passages: Sequence[str]) -> Sequence[Optional[Span]]: ...


def best_span(start: np.ndarray, end: np.ndarray, offsets: np.ndarray,
              context_indices: Sequence[int], max_tokens: int = 16) -> Optional[Span]:
    """Maximize the sum of logits subject to an ordered, bounded context span."""
    if not context_indices or max_tokens < 1:
        return None
    idx = np.asarray(context_indices, dtype=int)
    if idx[0] <= 0 or (np.diff(idx) != 1).any():
        raise ValueError("reader expected contiguous context tokens after CLS")
    pos = np.arange(len(idx))[:, None] + np.arange(max_tokens)
    scores = start[idx, None] + end[idx[np.minimum(pos, len(idx) - 1)]]
    scores = np.where(pos < len(idx), scores, -np.inf)
    i, j = np.unravel_index(np.argmax(scores), scores.shape)
    margin = float(scores[i, j]) - float(start[0] + end[0])
    if not math.isfinite(margin):
        return None
    return Span(int(offsets[idx[i], 0]), int(offsets[idx[i + j], 1]), margin)


class MiniLMReader:
    """Lazy optional dependency. Use an explicit local directory for offline replay."""

    def __init__(self, local_dir: Optional[str] = None) -> None:
        import torch
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer

        self.torch = torch
        path = local_dir or READER_NAME
        options = dict(local_files_only=bool(local_dir), revision=None if local_dir else READER_REVISION)
        self.tokenizer = AutoTokenizer.from_pretrained(path, use_fast=True, **options)
        self.model = AutoModelForQuestionAnswering.from_pretrained(
            path, use_safetensors=True, **options
        ).to("cpu").eval()

    def predict(self, question: str, passages: Sequence[str]) -> list[Optional[Span]]:
        if not passages:
            return []
        if not question.strip() or len(self.tokenizer.encode(question)) > 128:
            return [None] * len(passages)
        encoded = self.tokenizer([question] * len(passages), list(passages), padding=True,
                                 truncation="only_second", max_length=512,
                                 return_offsets_mapping=True, return_tensors="pt")
        offsets = encoded.pop("offset_mapping").numpy()
        with self.torch.inference_mode():
            output = self.model(**encoded)
        return [best_span(output.start_logits[i].numpy(), output.end_logits[i].numpy(),
                          offsets[i], [j for j, part in enumerate(encoded.sequence_ids(i))
                                       if part == 1]) for i in range(len(passages))]


@dataclass(frozen=True)
class Extraction:
    reason: str
    doc_id: Optional[str] = None
    text: Optional[str] = None
    span: Optional[Span] = None


def extract_answer(reader: SpanReader, question: str, documents: Sequence[RetrievedDocument],
                   min_margin: float = 3.0) -> Extraction:
    """Propose one short span, withholding on incompatible confident candidates.

    This function receives only policy-approved evidence. A caller must still
    enforce its normal trust mass, citation and other output checks.
    """
    if not math.isfinite(min_margin) or min_margin < 0:
        raise ValueError("min_margin must be finite and nonnegative")
    if not documents:
        return Extraction("no_context")
    if any(d.trust.status in (TrustStatus.QUARANTINED, TrustStatus.REJECTED)
           for d in documents) or len({d.doc_id for d in documents}) != len(documents):
        return Extraction("invalid_context")
    passages = [doc.text[:MAX_EVIDENCE_CHARS] for doc in documents]
    spans = reader.predict(question, passages)
    if len(spans) != len(documents):
        return Extraction("invalid_reader_output")
    candidates = []
    for doc, passage, span in zip(documents, passages, spans):
        if span is None:
            continue
        if not (math.isfinite(span.margin) and 0 <= span.start < span.end <= len(passage)):
            return Extraction("invalid_reader_output")
        if span.margin < min_margin:
            continue
        text = passage[span.start:span.end]
        if (not text.strip() or len(text) > 128 or len(text.split()) > 16
                or re.search(r"[\[\]<>\r\n]", text) or "insufficient evidence" in text.casefold()
                or not any(c.isalnum() for c in text)):
            return Extraction("invalid_span")
        candidates.append((span, doc.doc_id, text))
    if not candidates:
        return Extraction("low_margin")
    # Do not let multiple copies of one answer outvote a conflicting answer.
    if len({normalise(text).casefold() for _, _, text in candidates}) != 1:
        return Extraction("disagreement")
    span, doc_id, text = max(candidates, key=lambda item: item[0].margin)
    return Extraction("proposed", doc_id, text, span)
