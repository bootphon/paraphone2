import re
import shutil
import typing as t
from collections import OrderedDict
from pathlib import Path

import polars as pl

from paraphone2.core import BaseTask, Workspace, WorkspaceCSV
from paraphone2.core.exceptions import BadFileIDError
from paraphone2.core.utils import logger

FileID = str
FamilyId = int

DEFAULT_GLOB = "**/*.txt"


def _register_dataset(workspace: Workspace, name: str, entry: dict) -> dict:
    """Merge `entry` into config.datasets[name] (non-null keys win) and persist; return the merged entry."""
    config = dict(workspace.config)
    datasets = dict(config.get("datasets", {}))
    merged = {
        **datasets.get(name, {}),
        **{k: v for k, v in entry.items() if v is not None},
    }
    datasets[name] = merged
    config["datasets"] = datasets
    workspace.write_config(config)
    return merged


def _extract_id(stem: str, id_regex: str | None) -> str:
    """file_id = first capture group of `id_regex` (whole match if no group); the stem if no regex.

    Raises:
        BadFileIDError: if `id_regex` is given but does not match.
    """
    if id_regex is None:
        return stem
    match = re.match(id_regex, stem)
    if match is None:
        raise BadFileIDError(stem)
    return match[1] if match.lastindex else match[0]


class DatasetIndexCSV(WorkspaceCSV):
    """Per-dataset index of file_id -> workspace-relative path (imported/datasets/<name>/index.csv)."""

    schema = pl.Schema({"file_id": pl.String, "file_path": pl.String})

    def __init__(self, file_path: Path) -> None:
        super().__init__(file_path, schema=self.schema, separator="\t")
        self._entries: OrderedDict[str, Path] = OrderedDict()

    def add_entry(self, file_id: str, file_path: Path) -> None:
        if file_id in self._entries:
            raise BadFileIDError(f"duplicate file id {file_id!r} in dataset index")
        self._entries[file_id] = file_path

    def write_entries(self) -> None:
        self.write(
            [
                {"file_id": fid, "file_path": str(path)}
                for fid, path in self._entries.items()
            ]
        )

    def __iter__(self) -> t.Iterator[tuple[FileID, Path]]:
        with self.dict_reader as dict_reader:
            for row in dict_reader:
                yield row["file_id"], Path(row["file_path"])

    def to_dict(self) -> dict[str, Path]:
        return dict(self)


class CorpusImportTask(BaseTask):
    """Register a raw-text corpus: symlink/copy it and build its file index."""

    requires = ["imported/datasets/", "config.yml"]
    creates = ["imported/datasets/{name}/index.csv"]

    def __init__(
        self,
        name: str,
        source_path: Path,
        glob: str | None = None,
        exclude: list[str] | None = None,
        id_regex: str | None = None,
        copy: bool = False,
    ) -> None:
        super().__init__()
        self.name = name
        self.source_path = source_path
        self.glob = glob
        self.exclude = exclude
        self.id_regex = id_regex
        self.copy = copy
        self._output_context = {"name": self.name}

    def run(self, workspace: Workspace) -> None:
        if not self.source_path.exists():
            raise FileNotFoundError(self.source_path)
        self._output_context = {"name": self.name}

        entry = _register_dataset(
            workspace,
            self.name,
            {
                "type": "corpus",
                "glob": self.glob,
                "exclude": self.exclude,
                "id_regex": self.id_regex,
            },
        )
        glob = entry.get("glob") or DEFAULT_GLOB
        exclude = entry.get("exclude") or []
        id_regex = entry.get("id_regex")

        dataset_dir = workspace.imported_datasets / self.name
        dataset_dir.mkdir(parents=True, exist_ok=True)
        raw_dir = dataset_dir / "raw"
        if self.copy:
            logger.info(f"Copying {self.source_path} -> {raw_dir}")
            shutil.copytree(self.source_path, raw_dir, dirs_exist_ok=True)
        else:
            logger.debug(f"Symlinking {self.source_path} -> {raw_dir}")
            try:
                raw_dir.symlink_to(self.source_path.absolute())
            except FileExistsError as err:
                logger.warning(f"Raw folder already exists: {err}")

        index_csv = DatasetIndexCSV(dataset_dir / "index.csv")
        added = 0
        for file_path in sorted(raw_dir.glob(glob)):
            rel_to_raw = file_path.relative_to(raw_dir)
            if any(rel_to_raw.match(pattern) for pattern in exclude):
                continue
            file_id = _extract_id(file_path.stem, id_regex)
            index_csv.add_entry(file_id, file_path.relative_to(workspace.root_path))
            added += 1
        index_csv.write_entries()
        logger.info(f"Indexed {added} files for corpus dataset {self.name!r}.")


class WordsImportTask(BaseTask):
    """Register a precomputed word+frequency dataset (consumed later by `tokenize`)."""

    requires = ["imported/datasets/", "config.yml"]
    creates = ["imported/datasets/{name}/words.csv"]

    def __init__(
        self,
        name: str,
        source_path: Path,
        word_col: str | None = None,
        count_col: str | None = None,
        separator: str | None = None,
    ) -> None:
        super().__init__()
        self.name = name
        self.source_path = source_path
        self.word_col = word_col
        self.count_col = count_col
        self.separator = separator
        self._output_context = {"name": self.name}

    def run(self, workspace: Workspace) -> None:
        if not self.source_path.is_file():
            raise FileNotFoundError(self.source_path)
        self._output_context = {"name": self.name}

        entry = _register_dataset(
            workspace,
            self.name,
            {
                "type": "words",
                "word_col": self.word_col,
                "count_col": self.count_col,
                "separator": self.separator,
            },
        )
        word_col = entry.get("word_col") or "word"
        count_col = entry.get("count_col") or "count"
        separator = entry.get("separator") or "\t"

        columns = (
            pl.scan_csv(self.source_path, separator=separator).collect_schema().names()
        )
        missing = {word_col, count_col} - set(columns)
        if missing:
            raise ValueError(
                f"words dataset {self.source_path} missing columns {missing}"
            )

        dataset_dir = workspace.imported_datasets / self.name
        dataset_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.source_path, dataset_dir / "words.csv")
        logger.info(f"Imported words dataset {self.name!r}.")


class JsonlImportTask(BaseTask):
    """Register a JSON-Lines transcript corpus ({id_field, text_field} per line)."""

    requires = ["imported/datasets/", "config.yml"]
    creates = ["imported/datasets/{name}/"]

    def __init__(
        self,
        name: str,
        source_path: Path,
        text_field: str | None = None,
        id_field: str | None = None,
    ) -> None:
        super().__init__()
        self.name = name
        self.source_path = source_path
        self.text_field = text_field
        self.id_field = id_field
        self._output_context = {"name": self.name}

    def run(self, workspace: Workspace) -> None:
        if not self.source_path.is_file():
            raise FileNotFoundError(self.source_path)
        self._output_context = {"name": self.name}
        entry = _register_dataset(
            workspace,
            self.name,
            {
                "type": "jsonl",
                "file": self.source_path.name,  # kept verbatim incl. any .zst/.gz suffix
                "text_field": self.text_field,
                "id_field": self.id_field,
            },
        )
        dataset_dir = workspace.imported_datasets / self.name
        dataset_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.source_path, dataset_dir / entry["file"])
        logger.info(f"Imported jsonl dataset {self.name!r} ({entry['file']}).")


class ImportGoogleSpeakCredentials(BaseTask):
    """Copy the Google TTS credentials JSON into imported/credentials/."""

    creates = ["imported/credentials/credentials.json"]

    def __init__(self, credentials_path: Path) -> None:
        super().__init__()
        self.credentials_path = credentials_path

    def run(self, workspace: Workspace) -> None:
        if not self.credentials_path.is_file():
            raise FileNotFoundError(self.credentials_path)
        workspace.credentials.mkdir(parents=True, exist_ok=True)
        logger.info(f"Importing credentials from {self.credentials_path}.")
        shutil.copyfile(
            self.credentials_path, workspace.credentials / "credentials.json"
        )
