import pytest

from conftest import make_doc
from trace_rag.baselines.ragdefender import RAGDefenderPolicy, retained_indices


class Filter:
    def __init__(self, removed):
        self.removed = removed

    def defend(self, query, texts, return_indices):
        assert return_indices
        return [v for i, v in enumerate(texts) if i not in self.removed], self.removed


def test_official_filter_tracks_duplicate_text_by_position():
    docs = [make_doc("one", "same"), make_doc("two", "same"), make_doc("three", "other")]
    p = RAGDefenderPolicy("multi_hop", detector=Filter([0, 2]))
    decision = p.decide("question", "q", docs, ())
    assert decision.context_doc_ids == ("two",)
    assert decision.excluded_doc_ids == ("one", "three")
    assert decision.notes["task"] == "multi_hop"
    assert retained_indices(None, "q", ["x"]) == [0]
    assert retained_indices(None, "q", []) == []


@pytest.mark.parametrize("indices", [[0, 0], [-1], [2]])
def test_bad_filter_indices_cannot_silently_bypass_selection(indices):
    with pytest.raises(ValueError, match="indices"):
        retained_indices(Filter(indices), "q", ["a", "b"])
