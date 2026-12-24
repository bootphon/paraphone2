"""Add the length, frequency and ngram scores that `balance` and `subsample` use."""

import math
import typing as t
from collections import Counter

import polars as pl

from paraphone2.core import Workspace
from paraphone2.core.utils import logger
from paraphone2.pipeline.filter.base import PhoneticFilterTask
from paraphone2.pipeline.phonemize.tasks import PhonemizedWordsCSV
from paraphone2.pipeline.tokenize.tasks import TokenizedWordsCSV

from .model import NgramTables, score_sequence, tokenize_phonetic

# log10 probabilities; written for the word and, with the prefix `fake_`, for the fake
SCORES = (
    "token_unigram",
    "token_bigram",
    "type_unigram",
    "type_bigram",
    "type_trigram",
)

Ngram = tuple[str, ...]


class _TypeModel:
    """Witten-Bell smoothed 1- to 3-gram models of the word forms, each form counted once.

    As in Ku & Pierrehumbert (2026, arXiv:2610.24172), except that the real word of the pair is
    left out of the counts: otherwise its own ngrams make it look more probable.
    """

    ORDERS = (1, 2, 3)

    def __init__(self, forms: t.Iterable[Ngram]) -> None:
        self.counts: Counter[Ngram] = Counter()
        for form in forms:
            self.counts.update(self._ngrams(form))
        self.contexts: Counter[Ngram] = Counter()  # occurrences of each context
        self.followers: Counter[Ngram] = Counter()  # distinct phones after each context
        for ngram, count in self.counts.items():
            self.contexts[ngram[:-1]] += count
            self.followers[ngram[:-1]] += 1

    @classmethod
    def _ngrams(cls, form: t.Sequence[str]) -> list[Ngram]:
        padded = ("<s>", "<s>", *form, "</s>")
        return [
            padded[end - order : end]
            for order in cls.ORDERS
            for end in range(3, len(padded) + 1)
        ]

    def scores(self, form: t.Sequence[str], without: t.Sequence[str]) -> list[float]:
        """Log-probability of `form` for each order, with the word `without` left out."""
        own_counts = Counter(self._ngrams(without))
        own_contexts: Counter[Ngram] = Counter()
        own_followers: Counter[Ngram] = Counter()
        for ngram, count in own_counts.items():
            own_contexts[ngram[:-1]] += count
            own_followers[ngram[:-1]] += self.counts[ngram] == count

        def probability(ngram: Ngram) -> float:
            if not ngram:
                return 1 / self.followers[()]
            context = ngram[:-1]
            total = self.contexts[context] - own_contexts[context]
            if total <= 0:
                return probability(ngram[1:])
            count = self.counts[ngram] - own_counts[ngram]
            followers = self.followers[context] - own_followers[context]
            if count > 0:
                return count / (total + followers)
            return followers / (total + followers) * probability(ngram[1:])

        logprobs = [0.0] * len(self.ORDERS)
        for ngram in self._ngrams(form):
            logprobs[len(ngram) - 1] += math.log10(probability(ngram))
        return logprobs


class ScorePhoneticFilter(PhoneticFilterTask):
    """Add columns to the candidates: keeps every row, except the fakes that can't be scored.

    `length` (phones) and `frequency` (occurrences per million) of the word, `ngram_distance`
    between the word and the fake (as in `ngram`), and the ngram log-probabilities of both,
    estimated from the corpus (`token_*`) and from the list of word forms (`type_*`).
    """

    step_name = "score"
    requires = ["generated/phonemized/all.csv", "generated/tokenized/all.csv"]

    def transform(self, df: pl.DataFrame, workspace: Workspace) -> pl.DataFrame:
        counts = TokenizedWordsCSV(workspace.tokenized / "all.csv").to_dict()
        corpus: Counter[Ngram] = Counter()
        for word, phones in PhonemizedWordsCSV(workspace.phonemized / "all.csv"):
            corpus[tuple(phones)] += counts.get(word, 0)
        tables = NgramTables.from_corpus(corpus)
        types = _TypeModel(corpus)
        per_million = 1e6 / sum(counts.values())

        rows: list[dict[str, t.Any]] = []
        for word, phonetic, fake_phonetic in df.select(
            "word", "phonetic", "fake_phonetic"
        ).iter_rows():
            real, fake = tokenize_phonetic(phonetic), tokenize_phonetic(fake_phonetic)
            token_real = score_sequence(real, *tables)
            token_fake = score_sequence(fake, *tables)
            row: dict[str, t.Any] = {
                "length": len(real),
                "frequency": round(counts.get(word, 0) * per_million, 4),
                "ngram_distance": token_real.distance_to(token_fake),
            }
            for prefix, form, token in (
                ("", real, token_real),
                ("fake_", fake, token_fake),
            ):
                scores = (
                    token.unigram_bounded,
                    token.bigram_bounded,
                    *types.scores(form, without=real),
                )
                row |= {prefix + name: round(x, 6) for name, x in zip(SCORES, scores)}
            rows.append(row)

        columns = pl.DataFrame(rows, infer_schema_length=None)
        scored = df.with_columns(columns.get_columns())
        # the distance isn't finite when the fake has a bigram that the corpus never has
        finite = [math.isfinite(distance) for distance in columns["ngram_distance"]]
        if not all(finite):
            logger.warning(
                f"[{self.form}/{self.step_name}] dropped {len(finite) - sum(finite)} candidates "
                f"that can't be scored"
            )
        return scored.filter(pl.Series(finite))
