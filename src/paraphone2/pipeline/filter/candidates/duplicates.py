import collections
import typing as t

import polars as pl

from paraphone2.core import Workspace
from paraphone2.pipeline.filter.base import OrthographicFilterTask, PhoneticFilterTask
from paraphone2.pipeline.tokenize.tasks import TokenizedWordsCSV

_FREQ_COL = "_freq"


def _max_matching(
    candidates: dict[str, list[str]], priority: list[str]
) -> dict[str, str]:
    """Maximum word -> fake matching (each fake used once), Hopcroft-Karp.

    Starts from a greedy matching in `priority` order; augmenting paths never unmatch a word, so
    every word the greedy pass matched stays matched: frequent words are favoured when not all words
    can get a fake. Deterministic for a given input order.
    """
    word_of: dict[str, str] = {}  # fake -> word
    fake_of: dict[str, str] = {}  # word -> fake
    for word in priority:
        for fake in candidates[word]:
            if fake not in word_of:
                word_of[fake], fake_of[word] = word, fake
                break

    while True:
        # BFS layers from the free words
        dist: dict[str, float] = {}
        queue: collections.deque[str] = collections.deque()
        for word in priority:
            if word not in fake_of:
                dist[word] = 0
                queue.append(word)
        found = False
        while queue:
            word = queue.popleft()
            for fake in candidates[word]:
                other = word_of.get(fake)
                if other is None:
                    found = True
                elif other not in dist:
                    dist[other] = dist[word] + 1
                    queue.append(other)
        if not found:
            return fake_of

        # DFS along the layers (iterative): augment vertex-disjoint shortest paths
        for root in priority:
            if root in fake_of:
                continue
            stack: list[tuple[str, t.Iterator[str]]] = [(root, iter(candidates[root]))]
            path: list[
                tuple[str, str]
            ] = []  # (word, fake) edges, one per stack level below
            while stack:
                word, fakes = stack[-1]
                for fake in fakes:
                    other = word_of.get(fake)
                    if other is None:  # free fake: flip the alternating path
                        for w, f in [*path, (word, fake)]:
                            word_of[f], fake_of[w] = w, f
                        stack.clear()
                        break
                    if dist.get(other) == dist[word] + 1:
                        path.append((word, fake))
                        stack.append((other, iter(candidates[other])))
                        break
                else:  # dead end for this phase
                    dist[word] = float("inf")
                    stack.pop()
                    if path:
                        path.pop()


class _RemoveDuplicatesMixin:
    """Use each fake form once, keeping as many words as possible.

    A fake generated for several words is given to one of them. First, a maximum matching gives as
    many words as possible a fake of their own (frequent words first when not all can have one).
    Then each fake left over goes to its most frequent word, so later filters (ngram) still have a
    choice. A word loses all its rows only if no assignment could have kept it.
    """

    step_name = "remove-duplicates"
    requires = ["generated/tokenized/all.csv"]
    _fake_col: str

    def transform(self, df: pl.DataFrame, workspace: Workspace) -> pl.DataFrame:
        words_freq = TokenizedWordsCSV(workspace.tokenized / "all.csv").to_dict()
        pairs = (
            df.select("word", self._fake_col)
            .unique()
            .with_columns(
                pl.col("word")
                .replace_strict(words_freq, default=0, return_dtype=pl.Int64)
                .alias(_FREQ_COL)
            )
            .sort([_FREQ_COL, "word", self._fake_col], descending=[True, False, False])
        )
        candidates: dict[str, list[str]] = collections.defaultdict(list)
        for word, fake in pairs.select("word", self._fake_col).iter_rows():
            candidates[word].append(fake)
        priority = list(candidates)  # by frequency, then word

        owner = {f: w for w, f in _max_matching(candidates, priority).items()}
        for word in priority:  # fakes left over: most frequent word first
            for fake in candidates[word]:
                owner.setdefault(fake, word)

        keep = pl.DataFrame(
            {"word": list(owner.values()), self._fake_col: list(owner)},
            schema={"word": pl.String, self._fake_col: pl.String},
        )
        return df.join(keep, on=["word", self._fake_col], how="semi").unique(
            subset=[self._fake_col], keep="first", maintain_order=True
        )


class RemoveDuplicatesPhoneticFilter(_RemoveDuplicatesMixin, PhoneticFilterTask):
    _fake_col = "fake_phonetic"


class RemoveDuplicatesOrthographicFilter(
    _RemoveDuplicatesMixin, OrthographicFilterTask
):
    _fake_col = "fake_word"
