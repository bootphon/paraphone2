import collections
import logging
import typing as t
from pathlib import Path

import polars as pl
import tqdm
from phonemizer.backend import EspeakBackend
from phonemizer.separator import Separator

from paraphone2.core import BaseTask, ParaphoneError, Workspace, WorkspaceCSV
from paraphone2.core.utils import Phoneme, count_lines, logger, null_logger
from paraphone2.pipeline.imports.language import DictionaryCSV, installed_pack
from paraphone2.pipeline.tokenize.tasks import TokenizedWordsCSV

from .folding import Folding

_ESPEAK_LANGUAGES: dict[str, str] = {"en": "en-us", "fr": "fr-fr"}


class PhonemizeError(ParaphoneError):
    """A word could not be folded; the phonemization output is invalid and must be redone."""


class PhonemizedWordsCSV(WorkspaceCSV):
    """word -> phones (space-separated). Output of phonemize; consumed by syllabify/wuggy."""

    schema = pl.Schema({"word": pl.String, "phones": pl.String})

    def __init__(self, file_path: Path) -> None:
        super().__init__(file_path, schema=self.schema, separator="\t")

    def __iter__(self) -> t.Iterator[tuple[str, list[Phoneme]]]:
        with self.dict_reader as dict_reader:
            for row in dict_reader:
                yield row["word"], row["phones"].split(" ")

    def to_dict(self) -> dict[str, list[Phoneme]]:
        return {word: phones for word, phones in self}


class DictPhonemizer:
    """Dictionary-backed phonemizer: looks the word up in the pack's merged (already-folded) dict."""

    def __init__(self, workspace: Workspace) -> None:
        dictionary = DictionaryCSV(workspace.language_pack / "dict.csv")
        self.words_dict = {word: phonemes for word, phonemes, _ in dictionary}

    def phonemize(self, word: str) -> list[Phoneme]:
        """Raises KeyError if the word is not in the dictionary."""
        return self.words_dict[word]


class PhonemizerWrapper:
    """espeak fallback: phonemize via the `phonemizer` lib, then fold to the common inventory."""

    def __init__(self, workspace: Workspace) -> None:
        pack = installed_pack(workspace)
        self.folding = Folding.from_mapping(pack.phonetic.phonemizer_folding)
        logging.getLogger("phonemizer").setLevel(logging.CRITICAL)
        self.separator = Separator(phone=" ", word="")

        espeak_lang = _ESPEAK_LANGUAGES.get(workspace.lang)
        if espeak_lang is None:
            raise PhonemizeError(
                f"no espeak phonemization language mapped for {workspace.lang!r}"
            )
        if not EspeakBackend.is_supported_language(espeak_lang):
            raise PhonemizeError(
                f"espeak does not support {espeak_lang!r} (for lang {workspace.lang!r})"
            )

        self.backend = EspeakBackend(
            espeak_lang,
            language_switch="remove-utterance",
            logger=null_logger(),
        )

    def phonemize(self, word: str) -> list[Phoneme]:
        """Raises KeyError if espeak returns nothing; ValueError if folding fails."""
        phonemized = self.backend.phonemize(
            [word], separator=self.separator, strip=True
        )
        if not phonemized[0]:
            raise KeyError(word)
        return self.folding.fold(phonemized[0].strip().split(" "))


Phonemizer = DictPhonemizer | PhonemizerWrapper


class PhonemizeTask(BaseTask):
    requires = [
        "generated/tokenized/all.csv",
        "imported/language_pack/dict.csv",
        "imported/language_pack/*.yaml",
    ]
    creates = ["generated/phonemized/all.csv"]
    stats_subpath = Path("phonemize.yml")

    def __init__(self, dict_only: bool = True) -> None:
        super().__init__()
        self.dict_only = dict_only

    def load_phonemizers(self, workspace: Workspace) -> list[Phonemizer]:
        if self.dict_only:
            return [DictPhonemizer(workspace)]
        return [DictPhonemizer(workspace), PhonemizerWrapper(workspace)]

    def run(self, workspace: Workspace) -> None:
        workspace.phonemized.mkdir(parents=True, exist_ok=True)
        tokenized = TokenizedWordsCSV(workspace.tokenized / "all.csv")
        phonemizers = self.load_phonemizers(workspace)
        phonemized = PhonemizedWordsCSV(workspace.phonemized / "all.csv")

        self.stats = {p.__class__.__name__: 0 for p in phonemizers}
        self.stats["dropped"] = 0
        plicates: collections.Counter[str] = collections.Counter()
        pbar = tqdm.tqdm(total=count_lines(tokenized.file_path))

        logger.info("Phonemizing all tokenized words...")
        with phonemized.dict_writer as writer:
            writer.writeheader()
            for word, _ in tokenized:
                pbar.update()
                for phonemizer in phonemizers:
                    try:
                        phones = phonemizer.phonemize(word)
                    except KeyError:
                        continue
                    except ValueError as err:
                        raise PhonemizeError(
                            f"folding failed for {word!r}: {err}. Output is invalid — fix the "
                            f"foldings and re-run phonemize."
                        ) from err
                    plicates["".join(phones)] += 1
                    self.stats[phonemizer.__class__.__name__] += 1
                    writer.writerow({"word": word, "phones": " ".join(phones)})
                    break
                else:
                    self.stats["dropped"] += 1
                    logger.warning(f"Couldn't phonemize word {word}")

        self.stats["n_plicates_count"] = dict(collections.Counter(plicates.values()))
        names = [p.__class__.__name__ for p in phonemizers]
        total = sum(self.stats[name] for name in names)
        breakdown = ", ".join(f"{name}={self.stats[name]}" for name in names)
        logger.info(
            f"Phonemized {total} words ({breakdown}), "
            f"dropped {self.stats['dropped']}"
            + (" [dict-only]" if self.dict_only else "")
        )
