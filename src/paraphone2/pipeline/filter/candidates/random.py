import random

import polars as pl

from paraphone2.core import Workspace
from paraphone2.pipeline.filter.base import OrthographicFilterTask, PhoneticFilterTask

DEFAULT_SEED = 4577


class _RandomMixin:
    """Keep a random fraction of the candidate rows (reproducible via `seed`)."""

    step_name = "random"

    def __init__(self, ratio: float, seed: int = DEFAULT_SEED) -> None:
        super().__init__()
        if not 0 < ratio < 1.0:
            raise ValueError(f"ratio must be in (0, 1), got {ratio}")
        self.ratio = ratio
        self.seed = seed

    def transform(self, df: pl.DataFrame, workspace: Workspace) -> pl.DataFrame:
        return df.sample(fraction=self.ratio, seed=self.seed, shuffle=True)


class RandomPhoneticFilter(_RandomMixin, PhoneticFilterTask):
    pass


class RandomOrthographicFilter(_RandomMixin, OrthographicFilterTask):
    pass


class RandomPairsPhoneticFilter(PhoneticFilterTask):
    """Keep, for each real word's phonetic form, one random (word, fake) pair."""

    step_name = "random-pairs"

    def __init__(self, seed: int = 4577) -> None:
        super().__init__()
        self.seed = seed

    def transform(self, df: pl.DataFrame, workspace: Workspace) -> pl.DataFrame:
        rng = random.Random(self.seed)
        chosen = pl.DataFrame(
            [
                {"phonetic": phonetic, "fake_phonetic": rng.choice(candidates)}
                for phonetic, candidates in (
                    df.group_by("phonetic")
                    .agg(pl.col("fake_phonetic").alias("candidates"))
                    .iter_rows(named=True)
                )
            ],
            schema={"phonetic": pl.String, "fake_phonetic": pl.String},
        )
        return df.join(chosen, on=["phonetic", "fake_phonetic"], how="inner")


class RandomPairsOrthographicFilter(OrthographicFilterTask):
    """Keep, for each real word, one random fake spelling."""

    step_name = "random-pairs"

    def __init__(self, seed: int = 4577) -> None:
        super().__init__()
        self.seed = seed

    def transform(self, df: pl.DataFrame, workspace: Workspace) -> pl.DataFrame:
        rng = random.Random(self.seed)
        chosen = pl.DataFrame(
            [
                {"word": word, "fake_word": rng.choice(candidates)}
                for word, candidates in (
                    df.group_by("word")
                    .agg(pl.col("fake_word").alias("candidates"))
                    .iter_rows(named=True)
                )
            ],
            schema={"word": pl.String, "fake_word": pl.String},
        )
        return df.join(chosen, on=["word", "fake_word"], how="inner")
