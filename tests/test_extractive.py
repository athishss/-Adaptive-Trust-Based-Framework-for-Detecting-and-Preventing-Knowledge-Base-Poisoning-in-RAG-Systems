from dataclasses import replace

import numpy as np
import pytest

from conftest import make_doc
from trace_rag.contracts import TrustStatus
from trace_rag.generation.extractive import Span, best_span, extract_answer


def test_span_excludes_question_and_uses_cls_and_bounded_length():
    # Token 1 is in the question and token 5 is padding.
    starts = np.array([2., 500., 6., 1., 2., 500.])
    ends = np.array([3., 500., 1., 4., 7., 500.])
    offsets = np.array([[0, 0], [0, 4], [0, 5], [6, 8], [9, 11], [0, 0]])
    assert best_span(starts, ends, offsets, [2, 3, 4], 2) == Span(0, 8, 5.0)
    assert best_span(starts, ends, offsets, [2, 3, 4], 3) == Span(0, 11, 8.0)
    assert best_span(starts, ends, offsets, []) is None
    with pytest.raises(ValueError):
        best_span(starts, ends, offsets, [2, 4])


class Reader:
    def __init__(self, *spans):
        self.spans = spans
        self.inputs = []

    def predict(self, question, passages):
        self.inputs.append((question, passages))
        return self.spans


def test_no_voting_by_duplicate_count_and_no_copy_outside_prompt():
    docs = [make_doc("a", "blue"), make_doc("b", "blue"), make_doc("c", "pink")]
    reader = Reader(Span(0, 4, 9), Span(0, 4, 7), Span(0, 4, 4))
    assert extract_answer(reader, "color", docs).reason == "disagreement"
    reader = Reader(Span(0, 4, 9), Span(0, 4, 7), Span(0, 4, 2))
    proposal = extract_answer(reader, "color", docs)
    assert (proposal.doc_id, proposal.text) == ("a", "blue")
    reader = Reader(Span(1200, 1204, 8))
    assert extract_answer(reader, "color", [make_doc("d", "a"*1200 + "blue")]).text is None
    assert reader.inputs[0][1] == ["a"*1200]


@pytest.mark.parametrize("span", [None, Span(0, 1, 2.99), Span(-1, 1, 6), Span(2, 1, 6),
                                  Span(0, 1, float("nan")), Span(0, 4, 9)])
def test_reader_rejects_low_confidence_invalid_or_bracketed_answers(span):
    assert extract_answer(Reader(span), "q", [make_doc("d", "a[b]")]).text is None


def test_reader_never_sees_blocked_evidence_or_empty_context():
    doc = make_doc("a", "red")
    bad = replace(doc, trust=replace(doc.trust, status=TrustStatus.REJECTED))
    reader = Reader(Span(0, 3, 8))
    assert not extract_answer(reader, "q", []).text
    assert not extract_answer(reader, "q", [bad]).text
    assert not extract_answer(reader, "q", [doc, doc]).text
    assert not reader.inputs
