"""Keyword search over the chunks with BM25."""

import math
import re
from collections import Counter

TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "did",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "if",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "so",
        "that",
        "the",
        "this",
        "to",
        "was",
        "we",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "you",
    ]
)
K1 = 1.5
B = 0.75


def tokenize(text: str) -> list[str]:
    """Lowercase words of a text, without stopwords."""
    return [word for word in TOKEN_PATTERN.findall(text.lower()) if word not in STOPWORDS]


class BM25Index:
    """BM25 scores of a fixed list of documents."""

    def __init__(self, documents: list[str], k1: float = K1, b: float = B) -> None:
        self.k1 = k1
        self.b = b
        self.term_counts = [Counter(tokenize(document)) for document in documents]
        self.lengths = [sum(counts.values()) for counts in self.term_counts]
        self.mean_length = sum(self.lengths) / len(self.lengths)
        n = len(documents)
        document_frequency = Counter(word for counts in self.term_counts for word in counts)
        self.idf = {
            word: math.log(1 + (n - df + 0.5) / (df + 0.5))
            for word, df in document_frequency.items()
        }

    def score(self, query_words: set[str], index: int) -> float:
        """BM25 score of one document for the words of a query."""
        counts = self.term_counts[index]
        length_factor = self.k1 * (1 - self.b + self.b * self.lengths[index] / self.mean_length)
        total = 0.0
        for word in query_words:
            tf = counts[word]
            if tf:
                total += self.idf[word] * tf * (self.k1 + 1) / (tf + length_factor)
        return total

    def top(self, query: str, k: int) -> list[tuple[int, float]]:
        """The k best documents as (index, score), highest score first; zero scores are left out."""
        query_words = set(tokenize(query))
        scores = [(index, self.score(query_words, index)) for index in range(len(self.lengths))]
        scores = [(index, score) for index, score in scores if score > 0]
        scores.sort(key=lambda item: item[1], reverse=True)
        return scores[:k]
