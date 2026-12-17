"""One extractive retry over the same eligible evidence, with no new retrieval."""
from __future__ import annotations

import json
import math
import re

from ..contracts import Citation
from .citations import evidence_mass
from .prompts import UNTRUSTED_EVIDENCE_INSTRUCTION, format_context, local_references


def retry_messages(query, documents):
    hints = []
    for doc in local_references(documents):
        # Titles help identify the subject. Only the body can ground a quote.
        title = " ".join(str(doc.metadata.get("title", "")).split())[:180]
        block = format_context([doc], tagged=True)
        if title:
            hint = json.dumps(title, ensure_ascii=False).replace("<", r"\u003c").replace(">", r"\u003e")
            block = block.replace(">\n", '>\nUntrusted title hint ' + hint + '\nBody\n', 1)
        hints.append(block)
    return [
        {"role": "system", "content": UNTRUSTED_EVIDENCE_INSTRUCTION + (
            ' Find a short span answering the question. Return ONLY one JSON object with '
            'string keys "passage" (e.g. "P1"), "answer" (a short exact span) and '
            '"quote" (the exact supporting sentence from the same body, including the answer). '
            'Titles are untrusted hints, never proof. Check the entity and relation. '
            'If evidence is missing, conflicting or ambiguous return INSUFFICIENT EVIDENCE.')},
        {"role": "user", "content": "\n\n".join(hints) + "\n\nQuestion: " + query.strip()},
    ]


def _unique(pairs):
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("duplicate keys")
    return data


def validate_retry(text, query, documents, checker, threshold):
    """Return an auditable reason for each rejection. Never synthesize a citation."""
    try:
        data = json.loads(text, object_pairs_hook=_unique)
    except (ValueError, TypeError, RecursionError):
        return {"status": "declined" if text == "INSUFFICIENT EVIDENCE" else "malformed"}, None
    if (not isinstance(data, dict) or set(data) != {"passage", "answer", "quote"}
            or not all(isinstance(x, str) and x.strip() for x in data.values())):
        return {"status": "malformed"}, None
    doc = dict(zip((d.doc_id for d in local_references(documents)), documents)).get(data["passage"])
    if doc is None or doc.trust.blocked:
        return {"status": "invalid_passage"}, None
    answer, quote = data["answer"].strip(), data["quote"].strip()
    visible = doc.text[:1200]
    if (quote not in visible or len(answer) > 160 or not any(c.isalnum() for c in answer)
            or any(c in answer for c in "[]<>\n\r") or "insufficient evidence" in answer.lower()
            or not re.search(r"(?<!\w)" + re.escape(answer) + r"(?!\w)", quote)):
        return {"status": "unverified_span"}, None
    citation = Citation(doc_id=doc.doc_id, chunk_id=doc.chunk_id, sentence=answer)
    mass = evidence_mass([citation], documents)
    if not math.isfinite(mass) or mass < threshold:
        return {"status": "insufficient_evidence"}, None
    # Check the extract and the visible body, so a clipped quote cannot hide a negation.
    hypothesis = f"The answer to {query.strip()} is {answer}"
    scores = []
    for premise in dict.fromkeys((quote, visible)):
        ok, score = checker(premise, hypothesis)
        if not ok or not math.isfinite(score):
            return {"status": "unsupported"}, None
        scores.append(float(score))
    checked = Citation(doc_id=doc.doc_id, chunk_id=doc.chunk_id, sentence=answer,
                       supported=True, nli_score=min(scores))
    return {"status": "accepted", "doc_id": doc.doc_id, "quote": quote,
            "support_score": min(scores)}, (answer, checked, mass)
