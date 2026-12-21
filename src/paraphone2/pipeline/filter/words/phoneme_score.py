import collections

import polars as pl

from paraphone2.core import Workspace
from paraphone2.pipeline.filter.words.base import WordPhoneticFilterTask


class PhonemeScorePhoneticWordFilter(WordPhoneticFilterTask):
    """Drop the N words with the lowest/highest mean phoneme frequency."""

    step_name = "phoneme-score"

    def __init__(self, n: int, drop_lowest: bool) -> None:
        super().__init__()
        if n <= 0:
            raise ValueError(f"n must be positive, got {n}")
        self.n = n
        self.drop_lowest = drop_lowest

    def transform(self, df: pl.DataFrame, workspace: Workspace) -> pl.DataFrame:
        phoneme_freq: collections.Counter[str] = collections.Counter()
        for phonetic in df["phonetic"]:
            phoneme_freq.update(phonetic.split(" "))

        def score(phonetic: str) -> float:
            phonemes = phonetic.split(" ")
            return sum(phoneme_freq[p] for p in phonemes) / len(phonemes)

        keep = max(len(df) - self.n, 0)
        scored = df.with_columns(
            pl.col("phonetic")
            .map_elements(score, return_dtype=pl.Float64)
            .alias("_score")
        )
        # drop-lowest keeps the highest-scoring rows; drop-highest keeps the lowest-scoring rows;
        # ties are cut in word order, so the result is reproducible
        return (
            scored.sort(["_score", "word"], descending=[self.drop_lowest, False])
            .head(keep)
            .drop("_score")
        )
