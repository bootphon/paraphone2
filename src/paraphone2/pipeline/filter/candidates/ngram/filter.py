import math

import polars as pl

from paraphone2.core import Workspace, WuggyForm
from paraphone2.core.utils import logger
from paraphone2.pipeline.filter.base import (
    FilterTask,
    OrthographicFilterTask,
    PhoneticFilterTask,
)
from paraphone2.pipeline.phonemize.tasks import PhonemizedWordsCSV
from paraphone2.pipeline.tokenize.tasks import TokenizedWordsCSV

from .model import (
    DistanceMetric,
    NgramScores,
    NgramTables,
    Token,
    get_tokenizer,
    score_sequence,
)

_INF = float("inf")


def _build_corpus(
    workspace: Workspace, form: WuggyForm
) -> dict[tuple[Token, ...], int]:
    """Token-sequence -> summed corpus frequency: the ngram language-model training data."""
    counts = TokenizedWordsCSV(workspace.tokenized / "all.csv").to_dict()
    if form == "orthographic":
        return {tuple(word): count for word, count in counts.items()}
    corpus: dict[tuple[Token, ...], int] = {}
    for word, phones in PhonemizedWordsCSV(workspace.phonemized / "all.csv"):
        if word in counts:
            key = tuple(phones)
            corpus[key] = corpus.get(key, 0) + counts[word]
    return corpus


class _NgramSelectionMixin(FilterTask):
    """Keep, per real word, the N fakes whose ngram-score vector is closest to the word's."""

    step_name = "ngram"
    _real_col: str
    _fake_col: str

    def __init__(
        self, num: int, metric: DistanceMetric = "euclidean", normalize: bool = False
    ) -> None:
        super().__init__()
        if num <= 0:
            raise ValueError(f"num must be positive, got {num}")
        self.num = num
        self.metric: DistanceMetric = metric
        self.normalize = normalize

    def _score_forms(
        self, df: pl.DataFrame, tables: NgramTables, form: WuggyForm
    ) -> dict[str, NgramScores]:
        tokenizer = get_tokenizer(form)  # pyright: ignore[reportArgumentType]
        forms = set(df[self._real_col].drop_nulls().to_list())
        forms |= set(df[self._fake_col].drop_nulls().to_list())
        scored: dict[str, NgramScores] = {}
        for value in forms:
            try:
                scored[value] = score_sequence(
                    tokenizer(value), *tables, normalize=self.normalize
                )
            except ValueError:
                continue
        return scored

    def _distance(
        self, scored: dict[str, NgramScores], real: str, fake: str
    ) -> float | None:
        real_scores = scored.get(real)
        if real_scores is None:
            return None  # real form unscorable -> the whole word is dropped
        fake_scores = scored.get(fake)
        if fake_scores is None:
            return _INF
        try:
            distance = real_scores.distance_to(fake_scores, metric=self.metric)
        except (ValueError, OverflowError):
            return _INF
        return _INF if math.isnan(distance) else distance

    def transform(self, df: pl.DataFrame, workspace: Workspace) -> pl.DataFrame:
        tables = NgramTables.from_corpus(_build_corpus(workspace, self.form))
        scored = self._score_forms(df, tables, self.form)

        distances = [
            self._distance(scored, row[self._real_col], row[self._fake_col])
            for row in df.iter_rows(named=True)
        ]
        scored_df = df.with_columns(pl.Series("_dist", distances, dtype=pl.Float64))
        # fakes that can't be scored (distance inf) can't be ranked: never select them
        n_unscorable = scored_df.filter(pl.col("_dist").is_infinite()).height
        if n_unscorable:
            logger.warning(
                f"[{self.form}/ngram] {n_unscorable} candidates can't be scored; left out"
            )
        ranked = (
            scored_df.filter(
                pl.col("_dist").is_not_null() & pl.col("_dist").is_finite()
            )
            .sort(["_dist", self._fake_col], maintain_order=True)
            .group_by("word", maintain_order=True)
            .head(self.num)
        )
        enough = ranked.group_by("word").len().filter(pl.col("len") >= self.num)["word"]
        result = ranked.filter(pl.col("word").is_in(enough)).drop("_dist")
        dropped = df["word"].n_unique() - result["word"].n_unique()
        if dropped:
            logger.warning(
                f"[{self.form}/ngram] dropped {dropped} words with fewer than "
                f"{self.num} candidates"
            )
        return result


class NgramPhoneticFilter(_NgramSelectionMixin, PhoneticFilterTask):
    requires = ["generated/phonemized/all.csv", "generated/tokenized/all.csv"]
    _real_col = "phonetic"
    _fake_col = "fake_phonetic"


class NgramOrthographicFilter(_NgramSelectionMixin, OrthographicFilterTask):
    requires = ["generated/tokenized/all.csv"]
    _real_col = "word"
    _fake_col = "fake_word"
