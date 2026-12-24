"""Label each word with a split (dev, test...), alike in the columns of the candidates."""

import random
import re
import typing as t
from collections import Counter

import polars as pl

from paraphone2.core import ParaphoneError, Workspace
from paraphone2.core.utils import logger
from paraphone2.pipeline.filter.base import OrthographicFilterTask, PhoneticFilterTask

from .subsample import (
    DEFAULT_SEED,
    FAKE_PREFIX,
    GroupBy,
    check_columns,
    mean_signs,
)

SPLIT_COLUMN = "split"


class SplitError(ParaphoneError):
    """The sizes of the splits don't add up to the number of words."""


class SplitSize(t.NamedTuple):
    name: str
    size: int

    @classmethod
    def parse(cls, text: str) -> "SplitSize":
        """`name=number of words`."""
        match = re.fullmatch(r"([\w-]+)=(\d+)", text)
        if not match or int(match[2]) == 0:
            raise ValueError(f"{text!r} isn't NAME=SIZE")
        return cls(match[1], int(match[2]))


def deal(words: t.Sequence[str], sizes: t.Sequence[SplitSize]) -> dict[str, str]:
    """Deal ordered words to the splits, so that each one is spread evenly over the order."""
    dealt: Counter[str] = Counter()
    split_of: dict[str, str] = {}
    for i, word in enumerate(words, start=1):
        # the split furthest behind its share of the words so far
        name, _ = max(
            (split for split in sizes if dealt[split.name] < split.size),
            key=lambda split: split.size * i - dealt[split.name] * len(words),
        )
        dealt[name] += 1
        split_of[word] = name
    return split_of


class _SplitMixin:
    """Add a `split` column; a word and all its fakes are in the same split.

    The words are dealt at random within each group of `group_by`, and within the words that score
    higher (or lower) than their fakes for each score in `balance`: the splits then have about the
    same groups and the same balance.
    """

    step_name = "split"

    def __init__(
        self,
        sizes: t.Sequence[SplitSize],
        group_by: t.Sequence[GroupBy] = (),
        balance: t.Sequence[str] = (),
        seed: int = DEFAULT_SEED,
    ) -> None:
        super().__init__()
        if len({split.name for split in sizes}) != len(sizes):
            raise ValueError("the splits must have different names")
        self.sizes = tuple(sizes)
        self.group_by = tuple(group_by)
        self.balance = tuple(balance)
        self.seed = seed

    def transform(self, df: pl.DataFrame, workspace: Workspace) -> pl.DataFrame:
        scores = [name for s in self.balance for name in (s, FAKE_PREFIX + s)]
        check_columns(df, [by.column for by in self.group_by] + scores)
        n_words, total = df["word"].n_unique(), sum(split.size for split in self.sizes)
        if n_words != total:
            raise SplitError(
                f"the splits need {total} words but there are {n_words}; "
                f"run `subsample -n {total}` first, or change the sizes"
            )

        signs = mean_signs(df, self.balance)
        first = df.unique("word", keep="first").sort("word")
        columns = [first[by.column] for by in self.group_by]
        strata = {
            word: (
                tuple(by.group(v) for by, v in zip(self.group_by, values)),
                signs[word],
            )
            for word, *values in zip(first["word"], *columns)
        }
        words = list(strata)
        random.Random(self.seed).shuffle(words)
        words.sort(key=strata.__getitem__)
        split_of = deal(words, self.sizes)

        for name, size in self.sizes:
            members = [word for word in words if split_of[word] == name]
            shares = ", ".join(
                f"{score} {(sum(signs[w][i] for w in members) / size + 1) / 2:.1%}"
                for i, score in enumerate(self.balance)
            )
            logger.info(
                f"[{self.step_name}] {name}: {size} words"
                + (f"; the word scores higher in: {shares}" if shares else "")
            )
        return df.with_columns(
            pl.col("word").replace_strict(split_of).alias(SPLIT_COLUMN)
        )


class SplitPhoneticFilter(_SplitMixin, PhoneticFilterTask):
    pass


class SplitOrthographicFilter(_SplitMixin, OrthographicFilterTask):
    pass
