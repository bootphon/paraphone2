import polars as pl

from paraphone2.core import Workspace
from paraphone2.pipeline.filter.words.base import (
    WordOrthographicFilterTask,
    WordPhoneticFilterTask,
)


class _LengthMixin:
    step_name = "length"

    def __init__(self, min_length: int) -> None:
        super().__init__()
        if min_length <= 0:
            raise ValueError(f"min_length must be positive, got {min_length}")
        self.min_length = min_length


class LengthPhoneticWordFilter(_LengthMixin, WordPhoneticFilterTask):
    """Keep phonetic words with at least `min_length` phonemes."""

    def get_expression(self, workspace: Workspace, df: pl.DataFrame) -> pl.Expr:
        return pl.col("phonetic").str.split(" ").list.len() >= self.min_length


class LengthOrthographicWordFilter(_LengthMixin, WordOrthographicFilterTask):
    """Keep orthographic words with at least `min_length` letters."""

    def get_expression(self, workspace: Workspace, df: pl.DataFrame) -> pl.Expr:
        return pl.col("word").str.len_chars() >= self.min_length
