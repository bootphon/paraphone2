"""Estimates syllable boundaries on a text using the maximal onset principle.

This algorithm fully syllabifies a text from a list of onsets and
vowels. Input text must be in orthographic form (with word separators
only) or in phonemized form (with both word and phone
separators). Output text has syllable separators added at estimated
syllable boundaries. For exemples of vowels and onsets files, see the
directory `wordseg/data/syllabification`.


# Created by Lawrence Phillips & Lisa Pearl (2013), adapted by Alex
# Cristia (2015), converted from perl to python and integration in
# wordseg by Mathieu Bernard (2017). Credit is owed mainly to the
# original authors.
# Minor corrections by Hamilakis Nicolas (2026) inside of paraphone
"""

import typing as t

from paraphone2.core.utils import fmt_syllabic, null_logger

from .separator import Separator


class UnknownSymbolError(RuntimeError):
    pass


class NoVowelError(RuntimeError):
    pass


class NoOnsetError(RuntimeError):
    pass


class Syllabifier:
    """Syllabify a text given in phonological or orthographic form

    Syllabification errors can occur when the onsets and/or vowels are
    not adapted to the input text (see the `tolerant` parameter).

    Parameters
    ----------
    onsets
        The list of valid onsets in the `text`
    vowels
        The list of vowels in the `text`
    separator : Separator, optional
        Token separation in the `text`
    log : logging.Logger, optional
        Where to send log messages

    Raises
    ------
    ValueError
        If `onsets` or `vowels` are empty or are not lists.

    """

    def __init__(
        self,
        onsets: list[str],
        vowels: list[str],
        separator: Separator = Separator(),
        log=null_logger(),
    ) -> None:
        if (
            separator.phone is None
            or separator.syllable is None
            or separator.word is None
        ):
            raise ValueError("Syllabifier requires phone, syllable and word separators")
        self.phone_sep: str = separator.phone
        self.syll_sep: str = separator.syllable
        self.word_sep: str = separator.word

        if not isinstance(vowels, list) or not len(vowels):
            raise ValueError("invalid or empty vowels list")
        if not isinstance(onsets, list) or not len(onsets):
            raise ValueError("invalid or empty onsets list")

        self.onsets: set[tuple[str, ...]] = {
            tuple(t.cast(list[str], separator.tokenize(onset, level="phone")))
            for onset in onsets
        }
        self.vowels: set[str] = set(vowels)
        self.separator = separator
        self.log = log

        # all symbols that may legally appear in a word (for the unknown-symbol check)
        self.symbols: set[str] = set(self.vowels)
        for onset in self.onsets:
            self.symbols.update(onset)

    def syllabify(self, utterance: str, strip=False):
        """Add syllable boundaries to `utterance`; raises RuntimeError subclasses on failure."""
        # split the utterances into words
        words = t.cast(
            list[str],
            self.separator.tokenize(utterance, level="word", keep_boundaries=True),
        )
        # syllabify word per word, building the output from end to start
        output = ""
        for word in reversed(words):
            syllabified = self.phone_sep.join(self._syllabify_word(word, strip))
            if strip and not self.separator.remove(output):
                output = syllabified
            else:
                output = syllabified + self.word_sep + output
        return output

    def syllabify_word(self, word: str) -> str:
        """Syllabify a single phonemized word into the pipeline format "a b-k t".

        Raises:
            UnknownSymbolError / NoVowelError / NoOnsetError: on an un-syllabifiable word.
        """
        syllables: list[list[str]] = [[]]
        for token in self._syllabify_word(word, strip=True):
            if token == self.syll_sep:
                syllables.append([])
            else:
                syllables[-1].append(token)
        return fmt_syllabic(syllables)

    def _syllabify_word(self, word: str, strip: bool) -> list[str]:
        """Return a single word as a list of phones/boundary tokens with syllable boundaries added.

        Raises:
            UnknownSymbolError / NoVowelError / NoOnsetError: on an un-syllabifiable word.
        """
        phones = t.cast(list[str], self.separator.tokenize(word, level="phone"))

        unknown = self._unknown_char(phones)
        if unknown is not None:
            raise UnknownSymbolError(f'unknown symbol "{unknown}" in word "{phones}"')
        if not self._has_vowels(phones):
            raise NoVowelError(f'no vowel in word "{phones}"')

        input_word = list(phones)
        output_word: list[str] = []
        syllable: list[str] = []

        # read the phones from end to start
        while phones:
            char = phones.pop()
            syllable = [char] + syllable
            if char in self.vowels:
                phones, syllable = self._build_onset(phones, syllable)
                if strip and not output_word:
                    output_word = syllable
                else:
                    output_word = syllable + [self.syll_sep] + output_word
                syllable = []

        output_no_syll = [symbol for symbol in output_word if symbol != self.syll_sep]
        if input_word != output_no_syll:
            raise NoOnsetError(f'onset not found in "{input_word}"')
        return output_word

    def _build_onset(
        self, word: list[str], syllable: list[str]
    ) -> tuple[list[str], list[str]]:
        try:
            prevchar = word[-1]
            if prevchar not in self.vowels:
                onset: list[str] = []
                # take one phone at a time while the growing cluster stays a legal onset
                while len(word) and tuple([word[-1]] + onset) in self.onsets:
                    onset = [word.pop()] + onset
                syllable = onset + syllable
        except IndexError:  # no previous char
            pass
        return word, syllable

    def _unknown_char(self, word: list[str]) -> str | None:
        """Return the first symbol not in vowels/onsets, or None if all are known."""
        for symbol in word:
            if symbol not in self.symbols:
                return symbol
        return None

    def _has_vowels(self, word: list[str]) -> bool:
        return bool(self.vowels & set(word))
