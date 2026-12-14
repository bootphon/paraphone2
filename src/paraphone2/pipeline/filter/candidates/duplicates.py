import polars as pl

from paraphone2.core import Workspace
from paraphone2.pipeline.filter.base import OrthographicFilterTask, PhoneticFilterTask
from paraphone2.pipeline.tokenize.tasks import TokenizedWordsCSV

_FREQ_COL = "_freq"


class _RemoveDuplicatesMixin:
    """Drop rows that reuse a fake form, keeping the pair with the most frequent real word."""

    step_name = "remove-duplicates"
    requires = ["generated/tokenized/all.csv"]
    _fake_col: str

    def transform(self, df: pl.DataFrame, workspace: Workspace) -> pl.DataFrame:
        words_freq = TokenizedWordsCSV(workspace.tokenized / "all.csv").to_dict()
        return (
            df.with_columns(
                pl.col("word").replace(words_freq).cast(pl.Int64).alias(_FREQ_COL)
            )
            .sort(_FREQ_COL, descending=True, nulls_last=True)
            .unique(subset=[self._fake_col], keep="first")
            .drop(_FREQ_COL)
        )


class RemoveDuplicatesPhoneticFilter(_RemoveDuplicatesMixin, PhoneticFilterTask):
    _fake_col = "fake_phonetic"


class RemoveDuplicatesOrthographicFilter(
    _RemoveDuplicatesMixin, OrthographicFilterTask
):
    _fake_col = "fake_word"
