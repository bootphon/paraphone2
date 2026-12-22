import typing as t
from pathlib import Path

import polars as pl
import tqdm
from nltk.tokenize import SyllableTokenizer

from paraphone2.core import BaseTask, Workspace, WorkspaceCSV
from paraphone2.core.utils import (
    Phoneme,
    Syllable,
    check_syllabic,
    logger,
    parse_syllabic,
)
from paraphone2.pipeline.imports.language import (
    DictionaryCSV,
    installed_pack,
    require_orthographic,
)
from paraphone2.pipeline.phonemize.tasks import PhonemizedWordsCSV
from paraphone2.pipeline.tokenize.tasks import TokenizedWordsCSV

from .separator import Separator
from .syllabification import (
    NoOnsetError,
    NoVowelError,
    Syllabifier,
    UnknownSymbolError,
)


class SyllabifiedWordsCSV(WorkspaceCSV):
    """Phonetic syllabification: word -> phonetic + syllabic. Consumed by wuggy (phonetic lexicon)."""

    schema = pl.Schema(
        {"word": pl.String, "phonetic": pl.String, "syllabic": pl.String}
    )

    def __init__(self, file_path: Path) -> None:
        super().__init__(file_path, schema=self.schema, separator="\t")

    def __iter__(self) -> t.Iterator[tuple[str, list[Phoneme], list[Syllable]]]:
        with self.dict_reader as dict_reader:
            for row in dict_reader:
                yield (
                    row["word"],
                    row["phonetic"].split(" "),
                    parse_syllabic(row["syllabic"]),
                )

    def to_dict(self) -> dict[str, tuple[list[Phoneme], list[Syllable]]]:
        return {word: (phonetic, syllabic) for word, phonetic, syllabic in self}


class SyllabifiedOrthographicWordsCSV(WorkspaceCSV):
    """Orthographic syllabification: word -> syllabic (hyphenated). Consumed by wuggy (orthographic)."""

    schema = pl.Schema({"word": pl.String, "syllabic": pl.String})

    def __init__(self, file_path: Path) -> None:
        super().__init__(file_path, schema=self.schema, separator="\t")

    def __iter__(self) -> t.Iterator[tuple[str, str]]:
        with self.dict_reader as dict_reader:
            for row in dict_reader:
                yield row["word"], row["syllabic"]


class _OrthographicSyllabifier:
    """nltk syllable tokenizer, optionally shortcut by word dictionaries (first hit wins)."""

    def __init__(self, lang: str, dict_only: bool = False) -> None:
        self._nltk = SyllableTokenizer(lang=lang)
        self._dicts: list[tuple[str, dict[str, str]]] = []
        self.stats: dict[str, int] = {"nltk": 0}
        self.dict_only = dict_only

    def add_dict(self, name: str, mapping: dict[str, str]) -> None:
        self._dicts.append((name, mapping))
        self.stats[name] = 0

    def syllabify(self, word: str) -> str:
        """Raises KeyError when `dict_only` and the word is in no dictionary."""
        for name, wdict in self._dicts:
            if word in wdict:
                self.stats[name] += 1
                return wdict[word]

        if self.dict_only:
            raise KeyError(word)

        self.stats["nltk"] += 1
        return "-".join(self._nltk.tokenize(word))


class PhoneticSyllabifyTask(BaseTask):
    requires = [
        "generated/phonemized/all.csv",
        "imported/language_pack/dict.csv",
        "imported/language_pack/*.yaml",
    ]
    creates = ["generated/syllabified/phonetic.csv"]
    stats_subpath = Path("syllabify_phonetic.yaml")

    def __init__(self, dict_only: bool = True) -> None:
        super().__init__()
        self.dict_only = dict_only

    def _load_config(self, workspace: Workspace) -> tuple[list[str], list[str]]:
        pack = installed_pack(workspace)
        return pack.phonetic.onsets, pack.phonetic.vowels

    def run(self, workspace: Workspace) -> None:
        onsets, vowels = self._load_config(workspace)
        syllabifier = Syllabifier(
            onsets, vowels, Separator(phone=" ", syllable="/", word=";"), log=logger
        )
        dict_syllabic = DictionaryCSV(
            workspace.language_pack / "dict.csv"
        ).syllabic_map()

        phonemized = PhonemizedWordsCSV(workspace.phonemized / "all.csv")
        self.stats = {
            e.__name__: 0 for e in (NoVowelError, NoOnsetError, UnknownSymbolError)
        }
        self.stats["dropped_no_dict"] = 0
        workspace.syllabified.mkdir(parents=True, exist_ok=True)
        out_csv = SyllabifiedWordsCSV(workspace.syllabified / "phonetic.csv")

        count = 0
        from_dict = 0
        with out_csv.dict_writer as writer:
            writer.writeheader()
            for word, phones in tqdm.tqdm(phonemized):
                phonetic_form = " ".join(phones)
                dict_syllabic_form = dict_syllabic.get(word)
                if dict_syllabic_form:
                    syllabic = dict_syllabic_form
                    from_dict += 1
                elif self.dict_only:
                    self.stats["dropped_no_dict"] += 1
                    continue
                else:
                    try:
                        syllabic = syllabifier.syllabify_word(phonetic_form)
                    except RuntimeError as err:
                        logger.debug(f"couldn't syllabify {phonetic_form}: {err}")
                        self.stats[err.__class__.__name__] += 1
                        continue
                writer.writerow(
                    {
                        "word": word,
                        "phonetic": phonetic_form,
                        "syllabic": check_syllabic(syllabic),
                    }
                )
                count += 1
        logger.info(
            f"Phonetic: syllabified {count} ({from_dict} from dict), "
            f"dropped {sum(self.stats.values())}"
        )


class OrthographicSyllabifyTask(BaseTask):
    requires = ["generated/tokenized/all.csv", "imported/language_pack/dict.csv"]
    creates = ["generated/syllabified/orthographic.csv"]
    stats_subpath = Path("syllabify_orthographic.yaml")

    def __init__(self, dict_only: bool = True) -> None:
        super().__init__()
        self.dict_only = dict_only

    def run(self, workspace: Workspace) -> None:
        require_orthographic(workspace)
        words = TokenizedWordsCSV(workspace.tokenized / "all.csv").to_dict().keys()
        syllabifier = _OrthographicSyllabifier(
            lang=workspace.lang, dict_only=self.dict_only
        )

        # CELEX orthographic syllabifications from the pack dict; empty (-> nltk) where absent
        ortho_map = DictionaryCSV(
            workspace.language_pack / "dict.csv"
        ).ortho_syllabic_map()
        if ortho_map:
            syllabifier.add_dict("celex", ortho_map)

        workspace.syllabified.mkdir(parents=True, exist_ok=True)
        out_csv = SyllabifiedOrthographicWordsCSV(
            workspace.syllabified / "orthographic.csv"
        )
        count = 0
        dropped = 0
        with out_csv.dict_writer as writer:
            writer.writeheader()
            for word in words:
                try:
                    syllabic = syllabifier.syllabify(word)
                except KeyError:
                    dropped += 1
                    continue
                writer.writerow({"word": word, "syllabic": syllabic})
                count += 1
        self.stats = syllabifier.stats
        self.stats["dropped_no_dict"] = dropped
        logger.info(
            f"Orthographic: syllabified {count} ({syllabifier.stats}), dropped {dropped}"
        )
