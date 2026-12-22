import csv
import shutil
import typing as t
from pathlib import Path

import polars as pl
import pydantic
import yaml

from paraphone2.core import BaseTask, Workspace, WorkspaceCSV
from paraphone2.core.exceptions import ParaphoneError
from paraphone2.core.utils import Phoneme, Syllable, logger, parse_syllabic

SUPPORTED_PACK_FORMAT = 1


class LanguagePackError(ParaphoneError):
    """A language pack is missing files or has the wrong format."""


class DictionaryCSV(WorkspaceCSV):
    """A parsed dictionary: word -> phonetic (+ optional phonetic & orthographic syllabic). Shipped in a language pack."""

    schema = pl.Schema(
        {
            "word": pl.String,
            "phonetic": pl.String,
            "syllabic": pl.String,
            "ortho_syllabic": pl.String,
        }
    )

    def __init__(self, file_path: Path) -> None:
        super().__init__(file_path, schema=self.schema, separator="\t")

    def __iter__(self) -> t.Iterator[tuple[str, list[Phoneme], list[Syllable] | None]]:
        with self.dict_reader as dict_reader:
            for row in dict_reader:
                phonemes = row["phonetic"].split()
                syllabic = parse_syllabic(row["syllabic"]) if row["syllabic"] else None
                yield row["word"], phonemes, syllabic

    def syllabic_map(self) -> dict[str, str]:
        """word -> raw phonetic syllabic string, for entries that ship one."""
        with self.dict_reader as reader:
            return {row["word"]: row["syllabic"] for row in reader if row["syllabic"]}

    def ortho_syllabic_map(self) -> dict[str, str]:
        """word -> raw orthographic syllabic string, for entries that ship one."""
        with self.dict_reader as reader:
            return {
                row["word"]: row["ortho_syllabic"]
                for row in reader
                if row["ortho_syllabic"]
            }

    def pos_map(self) -> dict[str, str]:
        """word -> UPOS tag, for entries whose pack ships a `pos` column (empty otherwise)."""
        with self.dict_reader as reader:
            return {row["word"]: row["pos"] for row in reader if row.get("pos")}


class _WuggyFormConfig(pydantic.BaseModel):
    transform: str = "onc_by_vowel"


class _PhoneticForm(pydantic.BaseModel):
    vowels: list[str]  # canonical (IPA) nuclei; shared by syllabify + wuggy nucleus
    dictionary: str  # pack-relative merged canonical-IPA dict (dict.csv)
    onsets: list[str]  # pre-computed onset clusters (space-joined phonemes); syllabify
    phonemizer_folding: dict[str, str] = pydantic.Field(
        default_factory=dict
    )  # espeak->IPA
    wuggy: _WuggyFormConfig = pydantic.Field(default_factory=_WuggyFormConfig)


class _OrthographicVowels(pydantic.BaseModel):
    digraphs: list[str] = pydantic.Field(default_factory=list)
    accented: list[str] = pydantic.Field(default_factory=list)
    single: list[str]


class _OrthographicForm(pydantic.BaseModel):
    vowels: _OrthographicVowels
    dictionary: str  # same dict.csv; orthographic syllabification is the `ortho_syllabic` column
    wuggy: _WuggyFormConfig = pydantic.Field(default_factory=_WuggyFormConfig)


class _SynthConfig(pydantic.BaseModel):
    tts_alphabet: str = "ipa"
    language_code: str | None = None
    voices: dict[str, list[str]] = pydantic.Field(default_factory=dict)
    folding: dict[str, str] = pydantic.Field(default_factory=dict)
    supported: list[str] = pydantic.Field(default_factory=list)


class _TokenizerConfig(pydantic.BaseModel):
    engine: str = "regex"  # "regex" (default) | "mecab" (fugashi)
    non_letters: str | None = (
        None  # regex of chars to split raw text on; None → Unicode default
    )


class LanguagePack(pydantic.BaseModel):
    """`<lang>.yaml` — the consumer view of a paraphone_languages pack.

    Only the fields paraphone reads are typed; `provenance` passes through
    untyped (recorded into config.yml, never interpreted).
    """

    format_version: int
    lang: str
    canonical: str = "ipa"
    phonetic: _PhoneticForm
    orthographic: _OrthographicForm | None = None
    no_pos: bool = False
    pos_model: str | None = None
    pos_model_source: t.Literal["spacy", "huggingface"] = "spacy"
    synth: _SynthConfig = pydantic.Field(default_factory=_SynthConfig)
    tokenizer: _TokenizerConfig = pydantic.Field(default_factory=_TokenizerConfig)
    extras: dict[str, list[str]] = pydantic.Field(default_factory=dict)
    provenance: dict[str, t.Any] = pydantic.Field(default_factory=dict)

    @classmethod
    def load(cls, yaml_path: Path) -> "LanguagePack":
        """Parse a `<lang>.yaml` file.

        Raises:
            LanguagePackError: if the file is missing or the format is unsupported.
        """
        if not yaml_path.is_file():
            raise LanguagePackError(f"no pack config at {yaml_path}")
        pack = cls.model_validate(yaml.safe_load(yaml_path.read_text()))
        if pack.format_version != SUPPORTED_PACK_FORMAT:
            raise LanguagePackError(
                f"pack format {pack.format_version} != supported {SUPPORTED_PACK_FORMAT}"
            )
        return pack


def installed_pack(workspace: Workspace) -> "LanguagePack":
    """Load the `<lang>.yaml` that `import language` installed under imported/language_pack/."""
    return LanguagePack.load(workspace.language_pack / f"{workspace.lang}.yaml")


def _log_pack_contents(dict_path: Path, pack: LanguagePack) -> None:
    """Log which capabilities the installed pack provides (partial packs are allowed)."""
    with dict_path.open(newline="") as handle:
        columns = set(next(csv.reader(handle, delimiter="\t"), []))
    provides = {
        "phonetic": "phonetic" in columns,
        "phonetic-syllable": "syllabic" in columns,
        "orthographic-syllable": "ortho_syllabic" in columns,
        "orthographic-form": pack.orthographic is not None,
        "pos": "pos" in columns,
    }
    summary = ", ".join(
        f"{name}={'yes' if ok else 'no'}" for name, ok in provides.items()
    )
    logger.info(
        f"Pack {pack.lang!r} provides: {summary}" + (" (no_pos)" if pack.no_pos else "")
    )


def require_orthographic(workspace: Workspace) -> "_OrthographicForm":
    """Return the installed pack's orthographic form; raise if the language has none.

    Raises:
        LanguagePackError: the installed pack has no `orthographic:` section.
    """
    pack = installed_pack(workspace)
    if pack.orthographic is None:
        raise LanguagePackError(
            f"language pack for {workspace.lang!r} has no orthographic section; "
            f"orthographic generation is unavailable for this language"
        )
    return pack.orthographic


class ImportLanguageTask(BaseTask):
    """Validate a `paraphone_languages` pack (`<lang>.yaml` + dict.csv) and install it."""

    requires = ["imported/language_pack/", "config.yml"]
    creates = ["imported/language_pack/dict.csv"]

    def __init__(self, pack_path: Path, copy_extras: bool = False) -> None:
        super().__init__()
        self.pack_path = pack_path
        self.copy_extras = copy_extras

    def _pack_yaml(self) -> Path:
        yamls = sorted(self.pack_path.glob("*.yaml"))
        if len(yamls) != 1:
            raise LanguagePackError(
                f"expected exactly one <lang>.yaml in {self.pack_path}, found {len(yamls)}"
            )
        return yamls[0]

    def run(self, workspace: Workspace) -> None:
        yaml_path = self._pack_yaml()
        pack = LanguagePack.load(yaml_path)
        if pack.lang != workspace.lang:
            raise LanguagePackError(
                f"pack lang {pack.lang!r} != workspace lang {workspace.lang!r}"
            )
        dict_path = self.pack_path / pack.phonetic.dictionary
        if not dict_path.is_file():
            raise LanguagePackError(
                f"pack missing dictionary {pack.phonetic.dictionary!r}"
            )
        DictionaryCSV(dict_path).check_schema()

        logger.info(f"Installing {workspace.lang} language pack from {self.pack_path}")
        workspace.language_pack.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(dict_path, workspace.language_pack / "dict.csv")
        shutil.copyfile(yaml_path, workspace.language_pack / yaml_path.name)

        shutil.copyfile(dict_path, workspace.language_pack / "dict.csv")
        shutil.copyfile(yaml_path, workspace.language_pack / yaml_path.name)

        extras_src = self.pack_path / "extras"
        if extras_src.is_dir():
            extras_dst = workspace.language_pack / "extras"
            if extras_dst.is_symlink() or extras_dst.is_file():
                extras_dst.unlink()
            elif extras_dst.is_dir():
                shutil.rmtree(extras_dst)
            listed = ", ".join(sorted(pack.extras)) or "(none listed)"
            if self.copy_extras:
                shutil.copytree(extras_src, extras_dst)
                logger.info(f"Copied pack extras: {listed}")
            else:
                extras_dst.symlink_to(extras_src.resolve(), target_is_directory=True)
                logger.info(
                    f"Linked pack extras: {listed} (use --copy for a hard copy)"
                )

        config = dict(workspace.config)
        config["language_pack"] = {
            "lang": pack.lang,
            "built_at": pack.provenance.get("built_at"),
            "generator": pack.provenance.get("generator"),
            "source": str(self.pack_path),
        }
        _log_pack_contents(workspace.language_pack / "dict.csv", pack)
        workspace.write_config(config)
        logger.info(f"Imported {workspace.lang} language pack.")
