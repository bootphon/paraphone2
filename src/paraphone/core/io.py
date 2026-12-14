import abc
import csv
import typing as t
from contextlib import contextmanager
from csv import DictReader, DictWriter
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import polars as pl

from .exceptions import CSVFileError
from .utils import count_lines, logger


@dataclass(frozen=True)
class SchemaIssue:
    column: str
    expected: pl.DataType
    actual: pl.DataType | None
    reason: str


@dataclass(frozen=True)
class ValidationReport:
    path: Path
    issues: tuple[SchemaIssue, ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        return not self.issues

    def __bool__(self) -> bool:
        return self.ok


def validate_csv(
    path: Path, expected: pl.Schema, *, separator: str = ","
) -> ValidationReport:
    """Validate a CSV against an expected polars schema (structural + per-column cast)."""
    actual = dict(pl.scan_csv(path, separator=separator).collect_schema())
    issues: list[SchemaIssue] = []
    for col, exp_type in expected.items():
        if col not in actual:
            issues.append(SchemaIssue(col, exp_type, None, "column missing"))
            continue
        if actual[col] == exp_type:
            continue
        try:
            (
                pl.scan_csv(path, separator=separator)
                .select(pl.col(col).cast(exp_type, strict=True))
                .collect()
            )
        except (pl.exceptions.InvalidOperationError, pl.exceptions.ComputeError) as err:
            issues.append(
                SchemaIssue(col, exp_type, actual[col], f"cast failed: {err}")
            )
    return ValidationReport(path=path, issues=tuple(issues))


class WorkspaceCSV(abc.ABC):
    """Base for a typed workspace CSV: declares a polars `schema`, reads via polars or row-dicts."""

    schema: pl.Schema

    def __init__(
        self,
        file_path: Path,
        schema: pl.Schema | None = None,
        separator: str = "\t",
        file_has_header: bool = True,
    ) -> None:
        self.file_path = file_path
        self.separator = separator
        if schema is not None:
            self.schema = schema
        self.file_has_header = file_has_header

    @property
    def header(self) -> list[str]:
        return self.schema.names()

    @property
    def dict_reader(self) -> t.ContextManager[DictReader]:
        @contextmanager
        def _reader() -> t.Iterator[DictReader]:
            fieldnames = None if self.file_has_header else self.header
            try:
                with open(self.file_path, "r", newline="") as csv_file:
                    yield csv.DictReader(
                        csv_file, fieldnames=fieldnames, delimiter=self.separator
                    )
            except OSError as err:
                raise CSVFileError(self.file_path, err) from err

        return _reader()

    @property
    def dict_writer(self) -> t.ContextManager[DictWriter]:
        @contextmanager
        def _writer() -> t.Iterator[DictWriter]:
            try:
                with open(self.file_path, "w", newline="") as csv_file:
                    yield csv.DictWriter(
                        csv_file, fieldnames=self.header, delimiter=self.separator
                    )
            except OSError as err:
                raise CSVFileError(self.file_path, err) from err

        return _writer()

    @cached_property
    def lines_count(self) -> int:
        return count_lines(self.file_path)

    def to_polars(self) -> pl.DataFrame:
        """Read the file into a polars DataFrame, enforcing column membership against the schema."""
        df = pl.read_csv(
            source=self.file_path,
            separator=self.separator,
            has_header=self.file_has_header,
            new_columns=self.header if not self.file_has_header else None,
            null_values=[""],
        )
        missing = set(self.header) - set(df.columns)
        extra = set(df.columns) - set(self.header)
        if missing or extra:
            raise CSVFileError(
                self.file_path, f"columns mismatch. Missing: {missing}, Extra: {extra}"
            )
        return df.select(self.header)

    def write(self, data: list[dict]) -> None:
        with self.dict_writer as dict_writer:
            dict_writer.writeheader()
            for row_data in data:
                dict_writer.writerow(row_data)

    def check_schema(self) -> None:
        """Validate the file against `schema`.

        Raises:
            TypeError: if the file does not match the schema.
        """
        report = validate_csv(
            self.file_path, expected=self.schema, separator=self.separator
        )
        if not report.ok:
            for issue in report.issues:
                logger.warning(
                    f"  {issue.column}: {issue.reason} "
                    f"(expected {issue.expected}, got {issue.actual})"
                )
            raise TypeError(f"{self.file_path!r}: schema mismatch")

    @abc.abstractmethod
    def __iter__(self) -> t.Iterator[tuple]: ...
