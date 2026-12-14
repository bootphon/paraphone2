import re
import typing as t

from wuggy.plugins.baselanguageplugin import BaseLanguagePlugin

from paraphone2.core import ParaphoneError


class WuggyPluginError(ParaphoneError):
    """A lexicon entry could not be segmented into onset/nucleus/coda."""


class ParaphoneLanguagePlugin(BaseLanguagePlugin):
    """Shared wuggy-plugin plumbing for a paraphone language pack.

    Subclasses supply the per-form `transform` (and, for phonetic, phoneme-aware output).
    A lexicon row is `key \\t segmental \\t frequency`: wuggy calls `key` the "reference"
    (its lookup key + real-word blocklist entry) and `segmental` the syllabified form
    `transform` consumes; `frequency` is required but ignored by generation.
    """

    hidden_sequence = False

    def __init__(self, public_name: str) -> None:
        self.public_name = public_name
        # Repointed at our lexicon file by WuggyGenerator before load():
        self.default_data = ""
        self.default_word_lexicon = ""
        self.default_neighbor_lexicon = ""
        self.default_lookup_lexicon = ""


class PhoneticPlugin(ParaphoneLanguagePlugin):
    """`onc_by_vowel`: split a syllable's space-separated phonemes at the first vowel.

    Nuclei = the pack's phonetic `vowels`; multi-char IPA tokens ("eɪ", "dʒ") match whole.
    Output is space-joined phonemes so multi-char phonemes stay separable.
    """

    def __init__(self, vowels: t.Iterable[str], public_name: str) -> None:
        super().__init__(public_name)
        self.vowels = set(vowels)

    def _onset_nucleus_coda(
        self, phonemes: list[str]
    ) -> tuple[list[str], list[str], list[str]]:
        for i, phoneme in enumerate(phonemes):
            if phoneme in self.vowels:
                return phonemes[:i], [phoneme], phonemes[i + 1 :]
        raise WuggyPluginError(f"no vowel nucleus in syllable {phonemes!r}")

    def transform(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, input_sequence: str, frequency: float = 1
    ) -> "BaseLanguagePlugin.Sequence":
        syllables = input_sequence.split("-")
        representation = []
        for syllable in syllables:
            phonemes = [p for p in syllable.split(" ") if p]
            for group in self._onset_nucleus_coda(phonemes):
                representation.append(
                    self.Segment(len(syllables), len(group), " ".join(group))
                )
        representation.insert(0, self.Segment(len(syllables), 1, "^"))
        representation.append(self.Segment(len(syllables), 1, "$"))
        return self.Sequence(tuple(representation), frequency)

    def output_plain(self, sequence: tuple) -> str:  # pyright: ignore[reportIncompatibleMethodOverride]
        return " ".join(seg.letters for seg in sequence[1:-1] if seg.letters)

    def output_syllabic(self, sequence: tuple) -> str:  # pyright: ignore[reportIncompatibleMethodOverride]
        segments = [seg.letters for seg in sequence[1:-1]]
        syllables = (segments[i : i + 3] for i in range(0, len(segments), 3))
        return "-".join(
            " ".join(part for part in syllable if part) for syllable in syllables
        )


class OrthographicPlugin(ParaphoneLanguagePlugin):
    """`pre_transform`: regex ONC split of letter syllables on grapheme nuclei.

    `grapheme_vowels` is sorted longest-first (digraphs before singles) so the nucleus
    regex is greedy-correct. Output uses wuggy's base concatenating methods (letters).
    """

    def __init__(self, grapheme_vowels: t.Iterable[str], public_name: str) -> None:
        super().__init__(public_name)
        ordered = sorted(grapheme_vowels, key=len, reverse=True)
        nucleus = "(?:%s)" % "|".join(re.escape(v) for v in ordered)
        self.oncpattern = re.compile("(.*?)(%s)(.*)" % nucleus)

    def transform(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, input_sequence: str, frequency: int = 1
    ) -> "BaseLanguagePlugin.Sequence":
        return self.pre_transform(input_sequence, frequency=frequency, language=self)
