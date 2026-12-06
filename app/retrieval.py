"""Search over the store's policy and help documents.

Documents are split into chunks at each "## " heading, so a search result is
one section, such as warranty#rotor-warping-claims, that the assistant can
cite.

Ranking uses BM25, a standard keyword-scoring formula. I chose it over
embeddings on purpose: it needs no extra API or model download, it is fast
for a few dozen chunks, and every score can be explained by hand. The
trade-off is that it only matches the words people actually type (see the
README's "Known limitations" section).
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for",
    "from", "have", "how", "i", "if", "in", "is", "it", "my", "of", "on", "or",
    "should", "the", "their", "there", "this", "to", "was", "what", "when",
    "will", "with", "you", "your",
}


def tokenize(text: str) -> List[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [_stem(w) for w in words if w not in STOPWORDS]


def _stem(word: str) -> str:
    """Very small suffix stripper so "rotors" matches "rotor" and "warping" matches "warped"."""
    if word.endswith("ss"):
        return word
    for suffix in ("ing", "ed", "s"):
        if len(word) > len(suffix) + 2 and word.endswith(suffix):
            word = word[: -len(suffix)]
            break
    # Drop a final "e" so "brake", "brakes" and "braking" all become "brak".
    if len(word) > 3 and word.endswith("e"):
        word = word[:-1]
    return word


def _slug(heading: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", heading.lower()).strip("-")


@dataclass(frozen=True)
class Chunk:
    id: str        # e.g. "warranty#coverage"
    doc: str       # e.g. "warranty"
    title: str     # e.g. "Warranty Policy > Coverage"
    text: str


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    score: float


def load_chunks(docs_dir: Path) -> List[Chunk]:
    chunks: List[Chunk] = []
    for path in sorted(docs_dir.glob("*.md")):
        doc = path.stem
        doc_title = doc
        sections: List[Tuple[str, List[str]]] = []  # (heading, body lines)
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("# "):
                doc_title = line[2:].strip()
            elif line.startswith("## "):
                sections.append((line[3:].strip(), []))
            elif line.strip() and sections:
                sections[-1][1].append(line.strip())
        for heading, lines in sections:
            if lines:
                chunks.append(Chunk(id=f"{doc}#{_slug(heading)}", doc=doc,
                                    title=f"{doc_title} > {heading}", text=" ".join(lines)))
    return chunks


class BM25Index:
    def __init__(self, chunks: List[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        # Index the heading too: "Rotor warping claims" is a strong signal.
        self.docs = [Counter(tokenize(c.title + " " + c.text)) for c in chunks]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_len = sum(self.lengths) / max(len(self.lengths), 1)
        df: Counter = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(chunks)
        self.idf: Dict[str, float] = {
            term: math.log(1 + (n - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()
        }

    def search(self, query: str, top_k: int = 3) -> List[SearchResult]:
        terms = tokenize(query)
        scored = []
        for i, doc in enumerate(self.docs):
            score = 0.0
            for t in terms:
                tf = doc.get(t, 0)
                if tf == 0:
                    continue
                norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg_len)
                score += self.idf[t] * tf * (self.k1 + 1) / (tf + norm)
            if score > 0:
                scored.append(SearchResult(self.chunks[i], round(score, 3)))
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:top_k]
