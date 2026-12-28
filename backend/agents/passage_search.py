"""In-memory inverted index over verified text. No remote embedding calls."""

from collections import defaultdict
from math import log

from .mathworks import terms

GENERIC = {
    "implement",
    "example",
    "code",
    "need",
    "want",
    "please",
    "make",
    "give",
    "show",
    "me",
    "would",
    "explain",
    "tell",
    "could",
    "build",
    "create",
    "write",
    "simple",
    "step",
}


class PassageIndex:
    def __init__(self, pages):
        self.docs = []
        self.postings = defaultdict(list)
        for url, docs in pages.items():
            title = terms(url.rsplit("/", 1)[-1].removesuffix(".html"))
            for doc in docs:
                text = doc.page_content[:4000]
                headings = terms(text.partition("\n")[0]) | title
                words = terms(text) | headings
                position = len(self.docs)
                self.docs.append(doc)
                for word in words:
                    self.postings[word].append((position, 2 if word in headings else 1))

    def search(self, question, k):
        words = terms(question) - GENERIC
        scores = defaultdict(float)
        hits = defaultdict(int)
        coverage = defaultdict(float)
        size = len(self.docs)

        def weight(count):
            return log(1 + size / (1 + count))

        total = 0
        for word in sorted(words):
            postings = self.postings.get(word, ())
            importance = weight(len(postings))
            total += importance
            for index, boost in postings:
                scores[index] += importance * boost
                hits[index] += 1
                coverage[index] += importance
        # Heading boosts affect ranking only. Require two thirds of the query's
        # information weight so generic title terms cannot mask a missing concept.
        ranked = sorted(scores, key=scores.get, reverse=True)
        picked = []
        per_page = defaultdict(int)
        for i in ranked:
            if hits[i] < min(2, len(words)) or coverage[i] * 3 < 2 * total:
                continue
            doc = self.docs[i]
            url = doc.metadata["source"]
            if per_page[url] < 2:
                picked.append(doc)
                per_page[url] += 1
            if len(picked) == k:
                break
        return picked
