from pathlib import Path


class ParaphoneError(Exception):
    """Base class for all paraphone errors."""


class BadFileIDError(ParaphoneError):
    """A file id does not match the expected pattern."""


class UnsupportedError(ParaphoneError):
    """A requested action is not supported."""


class CSVFileError(ParaphoneError):
    """A CSV read/write failed; carries the offending path."""

    def __init__(self, file_path: Path, reason: Exception | str) -> None:
        super().__init__(f"CSV file error for {file_path}: {reason}")
        self.file_path = file_path
        self.reason = reason
