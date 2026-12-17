import collections
import io
import json
import re
import typing as t
from pathlib import Path

import polars as pl

from paraphone2.core import BaseTask, Workspace, WorkspaceCSV, open_text
from paraphone2.core.utils import logger
from paraphone2.pipeline.imports.language import DictionaryCSV, installed_pack
from paraphone2.pipeline.imports.tasks import DatasetIndexCSV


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
    """Tokenize every registered dataset into generated/tokenized/{all.csv, per_text/*.csv}."""

    requires = ["imported/language_pack/dict.csv", "config.yml"]
    creates = ["generated/tokenized/all.csv", "generated/tokenized/per_text/*.csv"]

    # Keep letters of any script plus apostrophe/hyphen (clitics, compounds); split on the rest.
    _DEFAULT_NON_LETTERS_RE: re.Pattern = re.compile(r"[^\w'-]+", re.UNICODE)

    def _dictionary_words(self, workspace: Workspace) -> set[str]:
        dict_path = workspace.language_pack / "dict.csv"
        if not dict_path.is_file():
            raise FileNotFoundError(
                f"no dict.csv in {workspace.language_pack}; run `import language` first"
            )
        return {word for word, _, _ in DictionaryCSV(dict_path)}

    def _tokenize_text(
        self, text: str, non_letters_re, dict_words, per_text, all_words
    ) -> None:
        candidates = non_letters_re.sub(" ", text).split()
        while candidates:
            candidate = candidates.pop().lower()
            if len(candidate) == 1:
                continue
            if candidate in dict_words:
                per_text.add_word(candidate)
                all_words.add_word(candidate)
            elif "-" in candidate:
                candidates += candidate.split("-")

    def _tokenize_file(
        self,
        text_path: Path,
        non_letters_re: re.Pattern,
        dict_words: set[str],
        per_text: TokenizedWordsCSV,
        all_words: TokenizedWordsCSV,
    ) -> None:
        with open_text(text_path) as text_file:
            for line in text_file:
                self._tokenize_text(
                    line, non_letters_re, dict_words, per_text, all_words
                )

    def _tokenize_jsonl(
        self,
        workspace,
        name,
        entry,
        non_letters_re,
        dict_words,
        all_words,
        per_text_dir,
    ) -> None:
        text_field = entry.get("text_field") or "transcript"
        id_field = entry.get("id_field") or "fileid"
        path = workspace.imported_datasets / name / entry["file"]
        with open_text(path) as handle:
            for raw in handle:
                raw = raw.strip()
                if not raw:
                    continue
                record = json.loads(raw)
                file_id = str(record.get(id_field) or "")
                per_text = TokenizedWordsCSV(per_text_dir / f"{file_id or name}.csv")
                self._tokenize_text(
                    record.get(text_field, ""),
                    non_letters_re,
                    dict_words,
                    per_text,
                    all_words,
                )
                per_text.write_entries()

    def _tokenize_corpus(
        self,
        workspace: Workspace,
        name: str,
        non_letters_re: re.Pattern,
        dict_words: set[str],
        all_words: TokenizedWordsCSV,
        per_text_dir: Path,
    ) -> None:
        index = DatasetIndexCSV(workspace.imported_datasets / name / "index.csv")
        for file_id, rel_path in index:
            text_path = workspace.root_path / rel_path
            per_text = TokenizedWordsCSV(per_text_dir / f"{file_id}.csv")
            try:
                self._tokenize_file(
                    text_path, non_letters_re, dict_words, per_text, all_words
                )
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
        lang = workspace.lang
        pack = installed_pack(workspace)
        non_letters_re = (
            re.compile(pack.tokenizer.non_letters)
            if pack.tokenizer.non_letters
            else self._DEFAULT_NON_LETTERS_RE
        )

        datasets = workspace.config.get("datasets", {})
        if not datasets:
            raise FileNotFoundError(
                "no datasets registered; run `import corpus`/`import words` first"
            )

        dict_words = self._dictionary_words(workspace)
        per_text_dir = workspace.tokenized / "per_text"
        per_text_dir.mkdir(parents=True, exist_ok=True)
        all_words = TokenizedWordsCSV(workspace.tokenized / "all.csv")

        for name, entry in datasets.items():
            match entry.get("type"):
                case "corpus":
                    self._tokenize_corpus(
                        workspace,
                        name,
                        non_letters_re,
                        dict_words,
                        all_words,
                        per_text_dir,
                    )
                case "words":
                    self._passthrough_words(
                        workspace, name, entry, all_words, per_text_dir
                    )
                case "jsonl":
                    self._tokenize_jsonl(
                        workspace,
                        name,
                        entry,
                        non_letters_re,
                        dict_words,
                        all_words,
                        per_text_dir,
                    )
                case other:
                    logger.warning(
                        f"dataset {name!r}: unknown type {other!r}, skipping"
                    )

        all_words.write_entries()
