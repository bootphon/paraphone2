import polars as pl

from paraphone2.core import Workspace
from paraphone2.pipeline.filter.base import OrthographicFilterTask, PhoneticFilterTask


class _MinCandidatesMixin:
    """Drop every candidate of a word that has fewer than N surviving fakes."""

    step_name = "min-candidates"

    def __init__(self, min_candidates: int) -> None:
        super().__init__()
        if min_candidates <= 0:
            raise ValueError(f"min_candidates must be positive, got {min_candidates}")
        self.min_candidates = min_candidates

    def transform(self, df: pl.DataFrame, workspace: Workspace) -> pl.DataFrame:
        return df.filter(pl.col("word").count().over("word") >= self.min_candidates)


class MinCandidatesPhoneticFilter(_MinCandidatesMixin, PhoneticFilterTask):
    pass


class MinCandidatesOrthographicFilter(_MinCandidatesMixin, OrthographicFilterTask):
    pass
