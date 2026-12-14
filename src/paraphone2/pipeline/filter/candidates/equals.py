import polars as pl

from paraphone2.core import Workspace
from paraphone2.pipeline.filter.base import OrthographicFilterTask, PhoneticFilterTask
from paraphone2.pipeline.imports.language import DictionaryCSV
from paraphone2.pipeline.phonemize.tasks import PhonemizedWordsCSV
from paraphone2.pipeline.tokenize.tasks import TokenizedWordsCSV


class EqualsPhoneticFilter(PhoneticFilterTask):
    """Drop pairs whose fake phonetic form equals the real word's phonetic form."""

    step_name = "equals"

    def get_expression(self, workspace: Workspace, df: pl.DataFrame) -> pl.Expr:
        return pl.col("phonetic") != pl.col("fake_phonetic")


class MostFrequentHomophonePhoneticFilter(PhoneticFilterTask):
    """Keep only the most frequent graphemic form within each homophone group.

    For every set of real words sharing a `phonetic` form, the word with the highest
    corpus frequency wins; rows whose `word` is not a winner are dropped (their fake-word
    pairs go with them). Frequencies come from the tokenized counts.
    """

    step_name = "homophones"
    requires = PhoneticFilterTask.requires + ["generated/tokenized/all.csv"]

    def transform(self, df: pl.DataFrame, workspace: Workspace) -> pl.DataFrame:
        word_freq = TokenizedWordsCSV(workspace.tokenized / "all.csv").to_dict()
        kept_words = (
            df.select(["word", "phonetic"])
            .unique()
            .with_columns(
                pl.col("word")
                .replace_strict(word_freq, default=0, return_dtype=pl.Int64)
                .alias("freq")
            )
            .sort("freq", descending=True)
            .unique(subset=["phonetic"], keep="first")
            .get_column("word")
        )
        return df.filter(pl.col("word").is_in(kept_words))


class WuggyHomophonesPhoneticFilter(PhoneticFilterTask):
    """Drop fake words whose phonetic form matches a real word's.

    Checks `fake_phonetic` against every real phonetic form (the pack dictionary plus the
    phonemized word list) so no generated candidate is accidentally a real word.
    """

    step_name = "wuggy-homophones"
    requires = [
        "imported/language_pack/dict.csv",
        "generated/phonemized/all.csv",
    ]

    def _load_real_phonetic_forms(self, workspace: Workspace) -> set[str]:
        """Collect every real word's phonetic form (space-joined phonemes)."""
        real_forms: set[str] = set()
        dictionary = DictionaryCSV(workspace.language_pack / "dict.csv")
        real_forms.update(" ".join(phonemes) for _, phonemes, _ in dictionary)
        phonemized = PhonemizedWordsCSV(workspace.phonemized / "all.csv")
        real_forms.update(" ".join(phones) for _, phones in phonemized)
        return real_forms

    def get_expression(self, workspace: Workspace, df: pl.DataFrame) -> pl.Expr:
        real_forms = self._load_real_phonetic_forms(workspace)
        return pl.col("fake_phonetic").is_in(real_forms).not_()


class HomographeOrthographicFilter(OrthographicFilterTask):
    """Drop fake spellings that are real words.

    Checks `fake_word` against every real orthographic form (the pack dictionary plus the
    corpus word list) so no generated candidate is accidentally a real word — the orthographic
    counterpart of the phonetic `wuggy-homophones` filter.
    """

    step_name = "homographe"
    requires = [
        "imported/language_pack/dict.csv",
        "generated/tokenized/all.csv",
    ]

    def _load_real_words(self, workspace: Workspace) -> set[str]:
        """Collect every real orthographic word form (pack dict + corpus)."""
        real_words: set[str] = set()
        dictionary = DictionaryCSV(workspace.language_pack / "dict.csv")
        real_words.update(word for word, _phonemes, _syllabic in dictionary)
        tokenized = TokenizedWordsCSV(workspace.tokenized / "all.csv")
        real_words.update(word for word, _count in tokenized)
        return real_words

    def get_expression(self, workspace: Workspace, df: pl.DataFrame) -> pl.Expr:
        real_words = self._load_real_words(workspace)
        return pl.col("fake_word").is_in(real_words).not_()
