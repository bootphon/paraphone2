import typing as t

import Levenshtein
import polars as pl

from paraphone2.core import Workspace
from paraphone2.pipeline.filter.base import OrthographicFilterTask, PhoneticFilterTask


class LevenshteinPhoneticFilter(PhoneticFilterTask):
    """Keep pairs whose phonetic edit distance is within a threshold.

    By default computes the distance on the raw phonetic strings. With encode_phonemes,
    each phoneme is remapped to a unique ASCII character (shared across both forms of the
    pair) so multi-character phonemes count as a single edit unit.

    Raises:
        AssertionError: If max_distance is not strictly positive.
    """

    step_name = "levenshtein"

    def __init__(self, max_distance: int, encode_phonemes: bool = False) -> None:
        super().__init__()
        assert max_distance > 0
        self.max_distance = max_distance
        self.encode_phonemes = encode_phonemes

    def _encode(self, pho_a: list[str], pho_b: list[str]) -> tuple[str, str]:
        """Remap two phoneme lists to ASCII strings via a map shared across both."""
        pho_map = {pho: chr(i) for i, pho in enumerate(set(pho_a + pho_b))}
        return (
            "".join(pho_map[pho] for pho in pho_a),
            "".join(pho_map[pho] for pho in pho_b),
        )

    def keep_row(self, row: dict[str, t.Any]) -> bool:
        if self.encode_phonemes:
            str_a, str_b = self._encode(
                row["phonetic"].split(" "), row["fake_phonetic"].split(" ")
            )
        else:
            str_a, str_b = row["phonetic"], row["fake_phonetic"]
        return Levenshtein.distance(str_a, str_b) <= self.max_distance


class LevenshteinOrthographicFilter(OrthographicFilterTask):
    """Keep pairs whose orthographic edit distance is within a threshold.

    Raises:
        AssertionError: If max_distance is not strictly positive.
    """

    step_name = "levenshtein"

    def __init__(self, max_distance: int) -> None:
        super().__init__()
        assert max_distance > 0
        self.max_distance = max_distance

    def get_expression(self, workspace: Workspace, df: pl.DataFrame) -> pl.Expr:
        return pl.struct("word", "fake_word").map_elements(
            lambda row: (
                Levenshtein.distance(row["word"], row["fake_word"]) <= self.max_distance
            ),
            return_dtype=pl.Boolean,
        )
