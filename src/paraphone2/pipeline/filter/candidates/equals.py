import typing as t
from pathlib import Path

import polars as pl

from paraphone2.core import Workspace
from paraphone2.core.utils import logger
from paraphone2.pipeline.filter.base import OrthographicFilterTask, PhoneticFilterTask
from paraphone2.pipeline.imports.language import (
    DictionaryCSV,
    SynthConfig,
    installed_pack,
)
from paraphone2.pipeline.phonemize.tasks import PhonemizedWordsCSV
from paraphone2.pipeline.synth.japanese import UnconvertibleError
from paraphone2.pipeline.synth.payload import (
    build_request,
    request_text,
    tts_inputs,
)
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

    With `tts`, words that would get the same audio are homophones too, e.g. de `n ɛ t` (nett) and
    `n ɛː t` (näht), as `ɛː` is folded to `ɛ`.
    """

    requires = PhoneticFilterTask.requires + ["generated/tokenized/all.csv"]

    def __init__(self, tts: bool = False) -> None:
        super().__init__()
        self.tts = tts
        self.step_name = "homophones-tts" if tts else "homophones"

    def transform(self, df: pl.DataFrame, workspace: Workspace) -> pl.DataFrame:
        sound = pl.col("phonetic")
        if self.tts:
            forms = df["phonetic"].unique().to_list()
            sent = tts_inputs(forms, installed_pack(workspace).synth)
            sound = sound.replace_strict(sent, return_dtype=pl.String)
        word_freq = TokenizedWordsCSV(workspace.tokenized / "all.csv").to_dict()
        kept_words = (
            df.select(["word", "phonetic"])
            .unique()
            .with_columns(
                pl.col("word")
                .replace_strict(word_freq, default=0, return_dtype=pl.Int64)
                .alias("freq"),
                sound.alias("sound"),
            )
            .sort(["freq", "word"], descending=[True, False])
            .unique(subset=["sound"], keep="first")
            .get_column("word")
        )
        return df.filter(pl.col("word").is_in(kept_words))


class WuggyHomophonesPhoneticFilter(PhoneticFilterTask):
    """Drop fake words whose phonetic form matches a real word's.

    Checks `fake_phonetic` against every real phonetic form (the pack dictionary plus the
    phonemized word list) so no generated candidate is accidentally a real word.

    With `tts`, the forms are compared as sent to the TTS, after the pack's `synth.folding`. This
    also drops fakes that differ from a real word but would get the same audio, e.g. de `h ɛː m t ə`
    and `h ɛ m t ə`, as `ɛː` is folded to `ɛ`.

    `extra_dicts` are `dict.csv` files of other packs, whose words also count as real.
    """

    requires = [
        "imported/language_pack/dict.csv",
        "generated/phonemized/all.csv",
    ]

    def __init__(self, tts: bool = False, extra_dicts: t.Sequence[Path] = ()) -> None:
        super().__init__()
        self.tts = tts
        self.extra_dicts = extra_dicts
        self.step_name = "wuggy-homophones-tts" if tts else "wuggy-homophones"

    def _load_real_phonetic_forms(self, workspace: Workspace) -> set[str]:
        """Collect every real word's phonetic form (space-joined phonemes)."""
        real_forms: set[str] = set()
        dictionary = DictionaryCSV(workspace.language_pack / "dict.csv")
        real_forms.update(" ".join(phonemes) for _, phonemes, _ in dictionary)
        phonemized = PhonemizedWordsCSV(workspace.phonemized / "all.csv")
        real_forms.update(" ".join(phones) for _, phones in phonemized)
        for path in self.extra_dicts:
            extra = DictionaryCSV(path)
            extra.check_schema()
            real_forms.update(" ".join(phonemes) for _, phonemes, _ in extra)
        return real_forms

    def _real_tts_inputs(self, real_forms: set[str], config: SynthConfig) -> set[str]:
        """The real forms as sent to the TTS, without those it can't take."""
        inputs: set[str] = set()
        skipped = 0
        for form in real_forms:
            try:
                inputs.add(request_text(build_request(form, config)))
            except UnconvertibleError:
                skipped += 1
        if skipped:
            logger.warning(
                f"[{self.step_name}] {skipped}/{len(real_forms)} real forms can't be sent to "
                f"the TTS: only compared by their phones"
            )
        return inputs

    def get_expression(self, workspace: Workspace, df: pl.DataFrame) -> pl.Expr:
        real_forms = self._load_real_phonetic_forms(workspace)
        is_real = pl.col("fake_phonetic").is_in(real_forms)
        if self.tts:
            config = installed_pack(workspace).synth
            real_inputs = self._real_tts_inputs(real_forms, config)
            # raises if a fake can't be sent to the TTS
            fake_inputs = tts_inputs(df["fake_phonetic"].unique().to_list(), config)
            same_audio = [f for f, sent in fake_inputs.items() if sent in real_inputs]
            is_real |= pl.col("fake_phonetic").is_in(same_audio)
        return is_real.not_()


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
