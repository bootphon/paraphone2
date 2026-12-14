import math
import typing as t
from collections import Counter

from paraphone2.core import WuggyForm

BOUNDARY = "_"

Token = str
Sequence = list[Token]
UnigramTable = dict[Token, float]
BigramTable = dict[tuple[Token, Token], float]
DistanceMetric = t.Literal["euclidean", "cosine", "absolute"]

_K = t.TypeVar("_K")  # a scored item: a Token (unigram) or a (Token, Token) bigram


def tokenize_phonetic(form: str) -> Sequence:
    """Split a space-separated phonetic form into a phoneme list ("n æ n" -> ["n","æ","n"])."""
    if not form.strip():
        raise ValueError(f"Cannot tokenize empty phonetic form: {form!r}")
    return form.split(" ")


def tokenize_orthographic(form: str) -> Sequence:
    """Split an orthographic form into a character list ("nan" -> ["n","a","n"])."""
    if not form.strip():
        raise ValueError(f"Cannot tokenize empty orthographic form: {form!r}")
    return list(form)


def get_tokenizer(form: WuggyForm) -> t.Callable[[str], Sequence]:
    """Return the tokenizer for the given form."""
    return tokenize_phonetic if form == "phonetic" else tokenize_orthographic


def with_boundaries(sequence: Sequence) -> Sequence:
    """Wrap a token sequence with boundary markers (["n"] -> ["_","n","_"])."""
    return [BOUNDARY] + sequence + [BOUNDARY]


def consecutive_pairs(sequence: Sequence) -> list[tuple[Token, Token]]:
    """All consecutive token pairs (["a","b","c"] -> [("a","b"),("b","c")])."""
    return list(zip(sequence[:-1], sequence[1:]))


def build_unigram_table(
    corpus: dict[tuple[Token, ...], int], bounded: bool
) -> UnigramTable:
    """Normalised unigram probability table P(token) from a frequency-weighted token corpus."""
    if not corpus:
        raise ValueError("Cannot build unigram table from empty corpus.")
    counts: Counter[Token] = Counter()
    for sequence, frequency in corpus.items():
        tokens = with_boundaries(list(sequence)) if bounded else list(sequence)
        for token in tokens:
            counts[token] += frequency
    total = sum(counts.values())
    return {token: count / total for token, count in counts.items()}


def build_bigram_table(
    corpus: dict[tuple[Token, ...], int], bounded: bool
) -> BigramTable:
    """Normalised conditional bigram table P(t2|t1) = count(t1,t2)/count(t1)."""
    if not corpus:
        raise ValueError("Cannot build bigram table from empty corpus.")
    unigram_counts: Counter[Token] = Counter()
    bigram_counts: Counter[tuple[Token, Token]] = Counter()
    for sequence, frequency in corpus.items():
        tokens = with_boundaries(list(sequence)) if bounded else list(sequence)
        for token in tokens:
            unigram_counts[token] += frequency
        for pair in consecutive_pairs(tokens):
            bigram_counts[pair] += frequency
    return {
        bigram: count / unigram_counts[bigram[0]]
        for bigram, count in bigram_counts.items()
    }


def sequence_logprob(
    items: t.Sequence[_K],
    table: t.Mapping[_K, float],
    normalize: bool = False,
) -> float:
    """Sum (or mean, if `normalize`) of log10 P(item) over a sequence; -inf for unseen items."""
    if not items:
        raise ValueError("Cannot score an empty sequence.")
    total = sum(
        math.log10(table[item]) if item in table and table[item] > 0 else float("-inf")
        for item in items
    )
    return total / len(items) if normalize else total


class NgramScores(t.NamedTuple):
    """The four ngram log-probability scores for a single word form."""

    unigram_unbounded: float
    unigram_bounded: float
    bigram_unbounded: float
    bigram_bounded: float

    def distance_to(
        self, other: "NgramScores", metric: DistanceMetric = "euclidean"
    ) -> float:
        """Distance between two score vectors; smaller = more similar phonotactic profile."""
        match metric:
            case "euclidean":
                return math.sqrt(sum((x - y) ** 2 for x, y in zip(self, other)))
            case "cosine":
                dot = sum(x * y for x, y in zip(self, other))
                mag_a = math.sqrt(sum(x**2 for x in self))
                mag_b = math.sqrt(sum(x**2 for x in other))
                if mag_a == 0 or mag_b == 0:
                    raise ValueError("zero-magnitude vector")
                return 1 - (dot / (mag_a * mag_b))
            case "absolute":
                return sum(abs(x - y) for x, y in zip(self, other)) / len(self)
        raise ValueError(f"Unknown distance metric: {metric!r}")


class NgramTables(t.NamedTuple):
    """Pre-computed unigram/bigram tables; built once, reused for every form."""

    unigram_unbounded: UnigramTable
    unigram_bounded: UnigramTable
    bigram_unbounded: BigramTable
    bigram_bounded: BigramTable

    @classmethod
    def from_corpus(cls, corpus: dict[tuple[Token, ...], int]) -> "NgramTables":
        return cls(
            unigram_unbounded=build_unigram_table(corpus, bounded=False),
            unigram_bounded=build_unigram_table(corpus, bounded=True),
            bigram_unbounded=build_bigram_table(corpus, bounded=False),
            bigram_bounded=build_bigram_table(corpus, bounded=True),
        )


def score_sequence(
    sequence: Sequence,
    unigram_unbounded: UnigramTable,
    unigram_bounded: UnigramTable,
    bigram_unbounded: BigramTable,
    bigram_bounded: BigramTable,
    normalize: bool = False,
) -> NgramScores:
    """All four ngram scores for a token sequence (tables must be pre-built)."""
    seq_bounded = with_boundaries(sequence)
    return NgramScores(
        unigram_unbounded=sequence_logprob(sequence, unigram_unbounded, normalize),
        unigram_bounded=sequence_logprob(seq_bounded, unigram_bounded, normalize),
        bigram_unbounded=sequence_logprob(
            consecutive_pairs(sequence), bigram_unbounded, normalize
        ),
        bigram_bounded=sequence_logprob(
            consecutive_pairs(seq_bounded), bigram_bounded, normalize
        ),
    )
