import collections
import io
import json
import os
import re
import typing as t
from pathlib import Path

import polars as pl

from paraphone2.core import BaseTask, ParaphoneError, Workspace, WorkspaceCSV, open_text
from paraphone2.core.utils import logger
from paraphone2.pipeline.imports.language import DictionaryCSV, installed_pack
from paraphone2.pipeline.imports.tasks import DatasetIndexCSV


class _WordExtractor(t.Protocol):
    def words(self, text: str) -> list[str]: ...


class _RegexWordExtractor:
    """The existing behaviour: split on non-letters, keep candidates present in the dict."""

    def __init__(self, non_letters_re: "re.Pattern", dict_words: set[str]) -> None:
        self._re = non_letters_re
        self._dict_words = dict_words

    def words(self, text: str) -> list[str]:
        out: list[str] = []
        candidates = self._re.sub(" ", text).split()
        while candidates:
            candidate = candidates.pop().lower()
            if len(candidate) == 1:
                continue
            if candidate in self._dict_words:
                out.append(candidate)
            elif "-" in candidate:
                candidates += candidate.split("-")
        return out


# Tokens with no usable reading / not real words. Keeps particles & auxiliaries (filtered later by
# the generic `pos` word-filter, like the other languages). Drops are the handoff §3 defaults.
_MECAB_DROP_POS1 = {"補助記号", "空白", "記号", "接頭辞", "接尾辞"}


class _MecabWordExtractor:
    """fugashi + a local UniDic dir. Emits each kept token's reading (pronBase, katakana)."""

    def __init__(self, unidic_dir: Path) -> None:
        try:
            import fugashi
        except ImportError as err:
            raise ParaphoneError(
                "the mecab tokenizer needs fugashi: `uv add fugashi`"
            ) from err

        # -r /dev/null avoids the "no mecabrc" error; -d points at the licensed UniDic dir.
        self._tagger = fugashi.Tagger(f'-r /dev/null -d "{unidic_dir}"')  # pyright: ignore[reportAttributeAccessIssue]

    def words(self, text: str) -> list[str]:
        out: list[str] = []
        for token in self._tagger(text):
            if token.is_unk:
                continue
            feat = token.feature
            if feat.pos1 in _MECAB_DROP_POS1:
                continue
            if (
                feat.pos1 == "感動詞" and feat.pos2 == "フィラー"
            ):  # fillers (えーと, あの)
                continue
            if feat.pos2 == "固有名詞":  # proper nouns
                continue
            reading = feat.pronBase
            if not reading or reading == "*":
                continue
            out.append(reading)
        return out


def iter_jsonl_texts(
    workspace: Workspace, name: str, entry: dict
) -> t.Iterator[tuple[str, str]]:
    """(record id, text) for each record of the `jsonl` dataset `name`; id is "" when missing.

    Field names come from the dataset entry in config.yml (`text_field`, default "transcript";
    `id_field`, default "fileid").
    """
    text_field = entry.get("text_field") or "transcript"
    id_field = entry.get("id_field") or "fileid"
    path = workspace.imported_datasets / name / entry["file"]
    with open_text(path) as handle:
        for raw in handle:
            raw = raw.strip()
            if not raw:
                continue
            record = json.loads(raw)
            yield str(record.get(id_field) or ""), record.get(text_field, "")


class TokenizedWordsCSV(WorkspaceCSV):
    """The canonical tokenized output: word -> count. Consumed by phonemize (09) / wuggy."""

    schema = pl.Schema({"word": pl.String, "count": pl.Int64})

    def __init__(self, file_path: Path) -> None:
        super().__init__(file_path, schema=self.schema, separator="\t")
        self.words: collections.Counter[str] = collections.Counter()

    def add_word(self, word: str, count: int = 1) -> None:
        self.words[word] += count

    def write_entries(self) -> None:
        self.write(
            [{"word": word, "count": count} for word, count in self.words.items()]
        )

    def __iter__(self) -> t.Iterator[tuple[str, int]]:
        with self.dict_reader as dict_reader:
            for row in dict_reader:
                yield row["word"], int(row["count"])

    def to_dict(self) -> dict[str, int]:
        return dict(self)

    def as_frequencies(self, normalise_per_million: bool = False) -> dict[str, float]:
        total = sum(count for _, count in self)
        scale = 1_000_000 if normalise_per_million else 1
        return {word: count / total * scale for word, count in self}


class TokenizeTask(BaseTask):
    """Tokenize every registered dataset into generated/tokenized/{all.csv, per_text/<dataset>/*.csv}."""

    requires = ["imported/language_pack/dict.csv", "config.yml"]
    creates = ["generated/tokenized/all.csv", "generated/tokenized/per_text/*/*.csv"]

    # Keep letters of any script plus apostrophe/hyphen (clitics, compounds); split on the rest.
    _DEFAULT_NON_LETTERS_RE: re.Pattern = re.compile(r"[^\w'-]+", re.UNICODE)

    def __init__(self, unidic_dir: str | None = None) -> None:
        super().__init__()
        self.unidic_dir = unidic_dir

    def _dictionary_words(self, workspace: Workspace) -> set[str]:
        dict_path = workspace.language_pack / "dict.csv"
        if not dict_path.is_file():
            raise FileNotFoundError(
                f"no dict.csv in {workspace.language_pack}; run `import language` first"
            )
        return {word for word, _, _ in DictionaryCSV(dict_path)}

    def _mecab_dict_dir(self, workspace: Workspace) -> Path:
        """UniDic dir for fugashi: the pack's imported `extras/mecab/`, else a --dict/$UNIDIC_PATH override."""
        bundled = workspace.language_pack / "extras" / "mecab"
        if bundled.is_dir():
            return bundled
        override = self.unidic_dir or os.environ.get("UNIDIC_PATH")
        if override and Path(override).is_dir():
            return Path(override)
        raise FileNotFoundError(
            f"mecab tokenizer needs UniDic: expected it in the pack at {bundled} "
            f"(re-import the jp pack built with PL14ter), or pass `tokenize --dict <path>` / "
            f"set $UNIDIC_PATH"
        )

    def _build_extractor(self, workspace: Workspace, pack: t.Any) -> _WordExtractor:
        if pack.tokenizer.engine == "mecab":
            return _MecabWordExtractor(self._mecab_dict_dir(workspace))
        non_letters_re = (
            re.compile(pack.tokenizer.non_letters)
            if pack.tokenizer.non_letters
            else self._DEFAULT_NON_LETTERS_RE
        )
        return _RegexWordExtractor(non_letters_re, self._dictionary_words(workspace))

    def _tokenize_text(
        self,
        text: str,
        extractor: _WordExtractor,
        per_text: TokenizedWordsCSV,
        all_words: TokenizedWordsCSV,
    ) -> None:
        for word in extractor.words(text):
            per_text.add_word(word)
            all_words.add_word(word)

    def _tokenize_file(
        self,
        text_path: Path,
        extractor: _WordExtractor,
        per_text: TokenizedWordsCSV,
        all_words: TokenizedWordsCSV,
    ) -> None:
        with open_text(text_path) as text_file:
            for line in text_file:
                self._tokenize_text(line, extractor, per_text, all_words)

    def _tokenize_jsonl(
        self,
        workspace: Workspace,
        name: str,
        entry: dict,
        extractor: _WordExtractor,
        all_words: TokenizedWordsCSV,
        per_text_dir: Path,
    ) -> None:
        """Per-text counts go to `per_text/<dataset>/<record id>.csv`, accumulated over records that
        share an id; records without an id go together into `per_text/<dataset>/_no_id.csv`."""
        dataset_dir = per_text_dir / name
        dataset_dir.mkdir(parents=True, exist_ok=True)
        per_text: dict[str, TokenizedWordsCSV] = {}
        for file_id, text in iter_jsonl_texts(workspace, name, entry):
            key = file_id or "_no_id"
            if key not in per_text:
                per_text[key] = TokenizedWordsCSV(dataset_dir / f"{key}.csv")
            self._tokenize_text(text, extractor, per_text[key], all_words)
        for counts in per_text.values():
            counts.write_entries()

    def _tokenize_corpus(
        self,
        workspace: Workspace,
        name: str,
        extractor: _WordExtractor,
        all_words: TokenizedWordsCSV,
        per_text_dir: Path,
    ) -> None:
        index = DatasetIndexCSV(workspace.imported_datasets / name / "index.csv")
        dataset_dir = per_text_dir / name  # file ids are only unique within a dataset
        dataset_dir.mkdir(parents=True, exist_ok=True)
        for file_id, rel_path in index:
            text_path = workspace.root_path / rel_path
            per_text = TokenizedWordsCSV(dataset_dir / f"{file_id}.csv")
            try:
                self._tokenize_file(text_path, extractor, per_text, all_words)
            except FileNotFoundError:
                self.record_error(f"missing text {file_id} at {text_path}", workspace)
                continue
            per_text.write_entries()

    def _passthrough_words(
        self,
        workspace: Workspace,
        name: str,
        entry: dict,
        all_words: TokenizedWordsCSV,
        per_text_dir: Path,
    ) -> None:
        word_col = entry.get("word_col") or "word"
        count_col = entry.get("count_col") or "count"
        separator = entry.get("separator") or "\t"
        words_path = workspace.imported_datasets / name / "words.csv"
        with open_text(words_path) as handle:
            df = pl.read_csv(io.StringIO(handle.read()), separator=separator)
        per_text = TokenizedWordsCSV(per_text_dir / f"{name}.csv")
        for row in df.iter_rows(named=True):
            per_text.add_word(str(row[word_col]), int(row[count_col]))
            all_words.add_word(str(row[word_col]), int(row[count_col]))
        per_text.write_entries()

    def run(self, workspace: Workspace) -> None:
        pack = installed_pack(workspace)
        extractor = self._build_extractor(workspace, pack)

        datasets = workspace.config.get("datasets", {})
        if not datasets:
            raise FileNotFoundError(
                "no datasets registered; run `import corpus`/`import words` first"
            )

        per_text_dir = workspace.tokenized / "per_text"
        per_text_dir.mkdir(parents=True, exist_ok=True)
        all_words = TokenizedWordsCSV(workspace.tokenized / "all.csv")

        for name, entry in datasets.items():
            match entry.get("type"):
                case "corpus":
                    self._tokenize_corpus(
                        workspace, name, extractor, all_words, per_text_dir
                    )
                case "words":
                    self._passthrough_words(
                        workspace, name, entry, all_words, per_text_dir
                    )
                case "jsonl":
                    self._tokenize_jsonl(
                        workspace, name, entry, extractor, all_words, per_text_dir
                    )
                case other:
                    logger.warning(
                        f"dataset {name!r}: unknown type {other!r}, skipping"
                    )

        all_words.write_entries()
