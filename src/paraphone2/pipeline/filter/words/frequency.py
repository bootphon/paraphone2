import polars as pl

from paraphone2.core import Workspace
from paraphone2.pipeline.filter.words.base import (
    WordOrthographicFilterTask,
    WordPhoneticFilterTask,
)
from paraphone2.pipeline.tokenize.tasks import TokenizedWordsCSV


class _FrequencyMixin:
    step_name = "frequency"
    requires = ["generated/tokenized/all.csv"]

    def __init__(self, fraction: float, drop_lowest: bool) -> None:
        super().__init__()
        if not 0.0 < fraction < 1.0:
            raise ValueError(f"fraction must be in (0, 1), got {fraction}")
        self.fraction = fraction
        self.drop_lowest = drop_lowest

    def transform(self, df: pl.DataFrame, workspace: Workspace) -> pl.DataFrame:
        word_freq = TokenizedWordsCSV(workspace.tokenized / "all.csv").to_dict()
        n = len(df)
        keep = n - round(self.fraction * n)
        if keep >= n:
            return df
        scored = df.with_columns(
            pl.col("word")
            .replace_strict(word_freq, default=0, return_dtype=pl.Int64)
            .alias("_freq")
        )
        # drop-lowest keeps the highest-count rows; drop-highest keeps the lowest-count rows;
        # ties are cut in word order, so the result is reproducible
        return (
            scored.sort(["_freq", "word"], descending=[self.drop_lowest, False])
            .head(keep)
            .drop("_freq")
        )


class FrequencyPhoneticWordFilter(_FrequencyMixin, WordPhoneticFilterTask):
    """Trim a frequency extreme from the phonetic word list."""


class FrequencyOrthographicWordFilter(_FrequencyMixin, WordOrthographicFilterTask):
    """Trim a frequency extreme from the orthographic word list."""
