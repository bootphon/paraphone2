"""Keep a number of words, with all their fakes, using the columns of the candidates."""

import random
import typing as t
from collections import defaultdict

import polars as pl

from paraphone2.core import ParaphoneError, Workspace
from paraphone2.core.utils import logger
from paraphone2.pipeline.filter.base import OrthographicFilterTask, PhoneticFilterTask

DEFAULT_SEED = 4577
FAKE_PREFIX = "fake_"  # score of the word in column `x`, of the fake in `fake_x`
_TIE = 2e-6  # scores are written with 6 decimals

Group = tuple[t.Any, ...]


class SubsampleError(ParaphoneError):
    """The candidates lack a column that the subsampling needs."""


class GroupBy(t.NamedTuple):
    """A column to group by: its values, or the bands between `bounds` if there are any."""

    column: str
    bounds: tuple[float, ...] = ()

    @classmethod
    def parse(cls, text: str) -> "GroupBy":
        """`column` or `column:1,5,20` (lower bounds of the bands after the first)."""
        column, _, bounds = text.partition(":")
        if not column:
            raise ValueError(f"no column in {text!r}")
        values = tuple(float(bound) for bound in bounds.split(",")) if bounds else ()
        if list(values) != sorted(set(values)):
            raise ValueError(f"the bounds of {text!r} must be increasing")
        return cls(column, values)

    def group(self, value: t.Any) -> t.Any:
        if not self.bounds:
            return value
        return sum(value >= bound for bound in self.bounds)


def sign(score: float, fake_score: float) -> int:
    """1 if the word has the higher score, -1 if the fake has, 0 if they are equal."""
    difference = score - fake_score
    return 0 if abs(difference) < _TIE else (1 if difference > 0 else -1)


def check_columns(df: pl.DataFrame, needed: t.Sequence[str]) -> None:
    """Raise if a column is missing or has missing values."""
    missing = [column for column in needed if column not in df.columns]
    if missing:
        raise SubsampleError(
            f"no column {', '.join(missing)} in the candidates (they have: "
            f"{', '.join(df.columns)}); `score` adds the lengths, frequencies and ngram scores"
        )
    nulls = [column for column in needed if df[column].null_count()]
    if nulls:
        raise SubsampleError(f"column {', '.join(nulls)} has missing values")


def mean_signs(
    df: pl.DataFrame, scores: t.Sequence[str]
) -> dict[str, tuple[float, ...]]:
    """For each word, its mean sign over its fakes, for each score."""
    signs: dict[str, list[tuple[int, ...]]] = defaultdict(list)
    columns = [df[score] for score in scores]
    fake_columns = [df[FAKE_PREFIX + score] for score in scores]
    for word, *values in zip(df["word"], *columns, *fake_columns):
        half = len(scores)
        signs[word].append(tuple(map(sign, values[:half], values[half:])))
    return {
        word: tuple(round(sum(s) / len(s), 6) for s in zip(*pairs))
        for word, pairs in signs.items()
    }


def quotas(sizes: t.Mapping[Group, int], num: int) -> dict[Group, int]:
    """Split `num` between the groups in proportion to their sizes (largest remainders)."""
    total = sum(sizes.values())
    split = {group: num * size // total for group, size in sizes.items()}
    by_remainder = sorted(sizes, key=lambda group: -(num * sizes[group] % total))
    for group in by_remainder[: num - sum(split.values())]:
        split[group] += 1
    return split


def _keep_balanced(
    words: list[str], signs: t.Mapping[str, tuple[float, ...]], num: int
) -> list[str]:
    """Drop words until `num` are left, first those that keep the signs from cancelling out."""
    alike: dict[tuple[float, ...], list[str]] = defaultdict(list)
    for word in words:
        alike[signs[word]].append(word)
    sums = [sum(values) for values in zip(*(signs[word] for word in words))]
    for _ in range(len(words) - num):
        drop = min(
            (values for values, left in alike.items() if left),
            key=lambda values: sum((a - b) ** 2 for a, b in zip(sums, values)),
        )
        alike[drop].pop()
        sums = [a - b for a, b in zip(sums, drop)]
    return [word for left in alike.values() for word in left]


class _SubsampleMixin:
    """Keep `num` words, with all their fakes.

    Without options the words are drawn at random. `group_by`: each group keeps its share of the
    words. Within a group, the words kept are the ones with the `lowest` or `highest` value of a
    column, or those that bring each score in `balance` closest to 50%: the share of the pairs where
    the word has a higher score than the fake (columns `x` and `fake_x`), averaged by word.
    """

    step_name = "subsample"

    def __init__(
        self,
        num: int,
        group_by: t.Sequence[GroupBy] = (),
        balance: t.Sequence[str] = (),
        lowest: str | None = None,
        highest: str | None = None,
        seed: int = DEFAULT_SEED,
    ) -> None:
        super().__init__()
        if num <= 0:
            raise ValueError(f"num must be positive, got {num}")
        if sum(map(bool, (balance, lowest, highest))) > 1:
            raise ValueError("give at most one of balance, lowest and highest")
        self.num = num
        self.group_by = tuple(group_by)
        self.balance = tuple(balance)
        self.lowest = lowest
        self.highest = highest
        self.seed = seed

    def _check_columns(self, df: pl.DataFrame) -> None:
        order = self.lowest or self.highest
        needed = [by.column for by in self.group_by] + ([order] if order else [])
        for score in self.balance:
            needed += [score, FAKE_PREFIX + score]
        check_columns(df, needed)

    def transform(self, df: pl.DataFrame, workspace: Workspace) -> pl.DataFrame:
        self._check_columns(df)
        n_words = df["word"].n_unique()
        if n_words <= self.num:
            if n_words < self.num:
                logger.warning(
                    f"[{self.step_name}] asked for {self.num} words but only {n_words} are left; "
                    f"keeping all"
                )
            return df

        # one row per word: the columns used below are the same for all its fakes, except an
        # `order` column that describes the pair, which is averaged
        first = df.unique("word", keep="first").sort("word")
        members: dict[Group, list[str]] = defaultdict(list)
        columns = [first[by.column] for by in self.group_by]
        for word, *values in zip(first["word"], *columns):
            group = tuple(by.group(v) for by, v in zip(self.group_by, values))
            members[group].append(word)
        split = quotas(
            {group: len(words) for group, words in members.items()}, self.num
        )

        signs = mean_signs(df, self.balance) if self.balance else {}
        order = self.lowest or self.highest
        means = (
            dict(df.group_by("word").agg(pl.col(order).mean()).iter_rows())
            if order
            else {}
        )
        rng = random.Random(self.seed)
        kept: set[str] = set()
        for group, words in members.items():
            rng.shuffle(words)
            if self.balance:
                kept.update(_keep_balanced(words, signs, split[group]))
            else:
                if order:
                    words.sort(key=means.__getitem__, reverse=self.highest is not None)
                kept.update(words[: split[group]])

        for i, score in enumerate(self.balance):
            before = sum(signs[word][i] for word in signs) / len(signs)
            after = sum(signs[word][i] for word in kept) / len(kept)
            logger.info(
                f"[{self.step_name}] {score}: the word scores higher in {(before + 1) / 2:.1%} "
                f"of the pairs before, {(after + 1) / 2:.1%} after"
            )
        logger.info(f"[{self.step_name}] kept {len(kept)} of {n_words} words")
        return df.filter(pl.col("word").is_in(list(kept)))


class SubsamplePhoneticFilter(_SubsampleMixin, PhoneticFilterTask):
    pass


class SubsampleOrthographicFilter(_SubsampleMixin, OrthographicFilterTask):
    pass
