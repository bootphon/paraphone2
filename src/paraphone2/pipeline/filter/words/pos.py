import json

import polars as pl

from paraphone2.core import UnsupportedError, Workspace
from paraphone2.core.utils import logger
from paraphone2.pipeline.filter.words.base import (
    WordOrthographicFilterTask,
    WordPhoneticFilterTask,
)
from paraphone2.pipeline.imports.language import DictionaryCSV


def _allowed_tags(workspace: Workspace) -> set[str]:
    """UPOS tags to keep, from config `pos.allowed`.

    Raises:
        ValueError: if `pos.allowed` is unset or empty.
    """
    allowed = workspace.config.get("pos", {}).get("allowed") or []
    if not allowed:
        raise ValueError(
            "no POS whitelist: set `pos: {allowed: [NOUN, VERB, ...]}` (UPOS) in config.yml"
        )
    return set(allowed)


def _word_pos(workspace: Workspace, form: str) -> dict[str, str]:
    """word -> UPOS: the pack dict's `pos` column first, the `word2pos.json` map filling gaps.

    Raises:
        UnsupportedError: no POS source at all (no dict POS column and no `word2pos.json`).
    """
    dict_pos = DictionaryCSV(workspace.language_pack / "dict.csv").pos_map()
    mapping_path = workspace.word2pos
    file_pos: dict[str, str] = (
        json.loads(mapping_path.read_text()) if mapping_path.is_file() else {}
    )
    if not dict_pos and not file_pos:
        raise UnsupportedError(
            f"[{form}/pos] POS filtering not available: this pack ships no dict POS and no "
            f"{mapping_path.name} was built. Build one with `extras pos-map` (needs a text "
            f"corpus — a words-only dataset can't be POS-tagged)."
        )
    if not file_pos:
        logger.warning(
            f"[{form}/pos] POS from dict only (no {mapping_path.name}); coverage may be "
            f"partial — run `extras pos-map` for fuller coverage"
        )
    return {**file_pos, **dict_pos}  # dict wins over the model map


class _POSMixin:
    step_name = "pos"
    requires = ["imported/language_pack/dict.csv"]

    def transform(self, df: pl.DataFrame, workspace: Workspace) -> pl.DataFrame:
        allowed = _allowed_tags(workspace)
        word_pos = _word_pos(workspace, self.form)  # pyright: ignore[reportAttributeAccessIssue]
        kept = [word for word, pos in word_pos.items() if pos in allowed]
        before = df["word"].n_unique()
        result = df.filter(pl.col("word").is_in(kept))
        dropped = before - result["word"].n_unique()
        if dropped:
            logger.warning(
                f"[{self.form}/pos] dropped {dropped} words "  # pyright: ignore[reportAttributeAccessIssue]
                f"(POS not in whitelist or unknown)"
            )
        return result


class POSPhoneticWordFilter(_POSMixin, WordPhoneticFilterTask):
    """Keep only phonetic word-list rows whose word has an allowed UPOS tag."""


class POSOrthographicWordFilter(_POSMixin, WordOrthographicFilterTask):
    """Keep only orthographic word-list rows whose word has an allowed UPOS tag."""
