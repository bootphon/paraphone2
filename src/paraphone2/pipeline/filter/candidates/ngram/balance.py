"""Pick the fakes of each word so that phonotactics alone can't tell words from fakes.

`ngram` picks the fakes closest to the word, but the word is still more probable than its fakes in
most pairs. Here the word is the more probable one in as close to 50% of the pairs as possible.
"""

import random
import typing as t
from collections import Counter, defaultdict

import numpy as np
import polars as pl

from paraphone2.core import ParaphoneError, Workspace
from paraphone2.core.utils import logger
from paraphone2.pipeline.filter.base import PhoneticFilterTask
from paraphone2.pipeline.filter.candidates.duplicates import max_matching
from paraphone2.pipeline.filter.candidates.subsample import (
    FAKE_PREFIX,
    Group,
    GroupBy,
    sign,
)
from paraphone2.pipeline.imports.language import installed_pack
from paraphone2.pipeline.synth.payload import tts_inputs

from .score import SCORES

DEFAULT_SEED = 4577
DEFAULT_GROUP_BY = (
    GroupBy("length", (4, 5, 6, 7, 8, 9)),
    GroupBy("frequency", (1, 5, 20)),
)
_WITHIN = 1.0  # weight of the balance within each word, relative to the overall balance
_CLOSENESS = 0.02  # weight of the ngram distance: only decides between similar balances
_MAX_PASSES = 15


class _Options(t.NamedTuple):
    """The fakes a word can get, closest first."""

    rows: list[int]
    fakes: list[str]  # with `tts`, as sent to the TTS
    distances: np.ndarray  # (fakes,)
    signs: (
        np.ndarray
    )  # (fakes, scores): 1 if the word is more probable, -1 if the fake is


def _assign(
    options: dict[str, _Options], priority: list[str], num: int
) -> dict[str, list[int]]:
    """`num` fakes for as many words as possible, each fake used once.

    One maximum matching per fake to give. A word that can't get all its fakes is left out.
    """
    chosen: dict[str, list[int]] = {word: [] for word in priority}
    used: set[str] = set()
    for _ in range(num):
        left = {
            word: [fake for fake in options[word].fakes if fake not in used]
            for word in chosen
        }
        matching = max_matching(left, list(chosen))
        for word, fake in matching.items():
            chosen[word].append(options[word].fakes.index(fake))
        used.update(matching.values())
        for word in chosen.keys() - matching.keys():  # its fakes are free again
            used.difference_update(options[word].fakes[i] for i in chosen.pop(word))
    return chosen


def _balance(
    options: dict[str, _Options],
    chosen: dict[str, list[int]],
    groups: dict[str, Group],
    rng: random.Random,
) -> None:
    """Swap the chosen fakes until the signs cancel out: overall, by group and within each word.

    Changes one fake at a time, while it helps, to one that no word uses.
    """
    used = {options[word].fakes[i] for word, picks in chosen.items() for i in picks}
    sums: dict[Group, np.ndarray] = {}
    sizes: Counter[Group] = Counter()
    for word, picks in chosen.items():
        mean = options[word].signs[picks].mean(axis=0)
        for group in ((), groups[word]):  # (): all words
            sizes[group] += 1
            sums[group] = sums.get(group, 0) + mean

    order = sorted(
        word for word, picks in chosen.items() if len(options[word].rows) > len(picks)
    )
    for _ in range(_MAX_PASSES):
        rng.shuffle(order)
        changed = 0
        for word in order:
            _rows, fakes, distances, signs = options[word]
            picks = chosen[word]
            num = len(picks)
            for position, old in enumerate(picks):
                # the current fake first: it is kept unless another one is better
                new = [old, *(i for i, fake in enumerate(fakes) if fake not in used)]
                if len(new) == 1:
                    continue
                current = signs[picks].sum(axis=0)
                means = (current - signs[old] + signs[new]) / num
                cost = _CLOSENESS * distances[new] / num + _WITHIN * (means**2).sum(
                    axis=1
                )
                for group in ((), groups[word]):
                    totals = sums[group] - current / num + means
                    cost += (totals**2).sum(axis=1) / sizes[group]
                best = int(cost.argmin())
                if cost[best] < cost[0] - 1e-12:
                    changed += 1
                    picks[position] = new[best]
                    used.remove(fakes[old])
                    used.add(fakes[new[best]])
                    for group in ((), groups[word]):
                        sums[group] = sums[group] - current / num + means[best]
        if changed <= len(chosen) / 1000:
            break


class BalancePhoneticFilter(PhoneticFilterTask):
    """Keep `num` fakes per word, so that the word is the more probable one in half of the pairs.

    Balances the scores added by `score`, overall, within each group of words (length x frequency)
    and, with several fakes, within each word. Each fake is used once; with `tts`, fakes that would
    get the same audio count as one. Drops the words with fewer than `num` fakes.
    """

    step_name = "balance"

    def __init__(
        self,
        num: int = 1,
        scores: t.Sequence[str] = SCORES,
        group_by: t.Sequence[GroupBy] = DEFAULT_GROUP_BY,
        seed: int = DEFAULT_SEED,
        tts: bool = False,
    ) -> None:
        super().__init__()
        if num <= 0:
            raise ValueError(f"num must be positive, got {num}")
        self.num = num
        self.scores = tuple(scores)
        self.group_by = tuple(group_by)
        self.seed = seed
        self.tts = tts

    def transform(self, df: pl.DataFrame, workspace: Workspace) -> pl.DataFrame:
        needed = ["ngram_distance", "frequency", *(by.column for by in self.group_by)]
        needed += [
            prefix + score for score in self.scores for prefix in ("", FAKE_PREFIX)
        ]
        missing = [column for column in needed if column not in df.columns]
        if missing:
            raise ParaphoneError(
                f"no column {', '.join(missing)} in the candidates; run the `score` filter first"
            )

        signs = np.array(
            [
                [sign(a, b) for a, b in zip(df[score], df[FAKE_PREFIX + score])]
                for score in self.scores
            ],
            dtype=float,
        ).T
        fakes = df["fake_phonetic"]
        if self.tts:
            sent = tts_inputs(fakes.unique().to_list(), installed_pack(workspace).synth)
            fakes = fakes.replace_strict(sent, return_dtype=pl.String)
        frequencies: dict[str, float] = {}
        groups: dict[str, Group] = {}
        candidates: dict[str, list[tuple[float, str, int]]] = defaultdict(list)
        columns = [df[by.column] for by in self.group_by]
        for i, (word, fake, distance, frequency, *values) in enumerate(
            zip(
                df["word"],
                fakes,
                df["ngram_distance"],
                df["frequency"],
                *columns,
            )
        ):
            candidates[word].append((distance, fake, i))
            frequencies[word] = frequency
            groups[word] = tuple(by.group(v) for by, v in zip(self.group_by, values))
        options: dict[str, _Options] = {}
        for word, found in candidates.items():
            found.sort()
            rows = [i for _distance, _fake, i in found]
            options[word] = _Options(
                rows,
                [fake for _distance, fake, _i in found],
                np.array([distance for distance, _fake, _i in found]),
                signs[rows],
            )

        priority = sorted(options, key=lambda word: (-frequencies[word], word))
        chosen = _assign(options, priority, self.num)
        if len(chosen) < len(options):
            logger.warning(
                f"[{self.form}/{self.step_name}] dropped {len(options) - len(chosen)} words that "
                f"can't get {self.num} fakes of their own"
            )
        _balance(options, chosen, groups, random.Random(self.seed))

        rows = sorted(
            options[word].rows[i] for word, picks in chosen.items() for i in picks
        )
        for score, wins in zip(self.scores, (signs[rows].mean(axis=0) + 1) / 2):
            logger.info(
                f"[{self.form}/{self.step_name}] {score}: the word is the more probable one in "
                f"{wins:.1%} of the pairs"
            )
        return df[rows]
