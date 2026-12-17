"""Optional title index for the diagnostic-size, changing collection.

Rank the full title with BM25. Only the highest-scoring title can nominate
a passage, and its whole multi-word name must occur in the question.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict


def _terms(text: str) -> list[str]:
    folded = re.sub(r"\b(?:[a-z]\.){2,}", lambda m: m.group().replace(".", ""),
                    text.casefold())
    return re.findall(r"[^\W_]+", folded)


class TitleIndex:
    def __init__(self, titles: dict[str, str]):
        self.titles = titles
        self.postings = defaultdict(list)
        self.lengths = {}
        for key, title in titles.items():
            terms = _terms(title)
            self.lengths[key] = len(terms)
            for term, freq in Counter(terms).items():
                self.postings[term].append((key, freq))
        self.average = sum(self.lengths.values()) / max(1, len(titles))

    def nominate(self, question: str) -> str | None:
        terms = _terms(question)
        scores = Counter()
        for term in dict.fromkeys(terms):
            hits = self.postings.get(term, ())
            idf = math.log(1 + (len(self.titles) - len(hits) + .5) / (len(hits) + .5))
            for key, freq in hits:
                norm = .25 + .75 * self.lengths[key] / self.average
                scores[key] += idf * freq * 2.2 / (freq + 1.2 * norm)
        if not scores:
            return None
        winner = min(scores, key=lambda key: (-scores[key], key))
        name = _terms(re.split(r"[:(]", self.titles[winner], maxsplit=1)[0])
        if len(name) >= 2 and f" {' '.join(name)} " in f" {' '.join(terms)} ":
            return winner
        return None
