import bz2
import collections.abc
import gzip
import importlib
import io
import logging
import lzma
import os
import typing as t
from contextlib import contextmanager
from datetime import datetime
from fractions import Fraction
from itertools import tee, zip_longest
from logging import Formatter, StreamHandler
from pathlib import Path

Phoneme = str
Syllable = list[str]
OrthographicSyllab = str

# single-stream codecs by file suffix; `.tar`/`.tgz` (multi-file) are NOT handled here.
_STREAM_OPENERS: dict[str, t.Callable] = {
    ".gz": gzip.open,
    ".bz2": bz2.open,
    ".xz": lzma.open,
}

logger = logging.getLogger("paraphone")
logger.setLevel(logging.DEBUG)
stream_handler = StreamHandler()
stream_handler.setLevel(logging.INFO)
stream_handler.setFormatter(Formatter("[%(levelname)s] %(message)s"))
logger.addHandler(stream_handler)


def setup_file_handler(cmd_name: str, folder: Path) -> None:
    """Attach a per-command DEBUG log file handler to the package logger."""
    folder.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(
        folder / f"{cmd_name}_{datetime.now().isoformat()}"
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(Formatter("[%(levelname)s]:%(name)s|%(message)s"))
    logger.addHandler(file_handler)


def null_logger() -> logging.Logger:
    """A logger that discards everything; default for functions that take one."""
    log = logging.getLogger("nulllogger")
    log.addHandler(logging.NullHandler())
    return log


def pairwise(iterable: t.Iterable[t.Any]) -> t.Iterator[tuple[t.Any, t.Any]]:
    """s -> (s0, s1), (s2, s3), ..."""
    a = iter(iterable)
    return zip(a, a)


def consecutive_pairs(iterable: t.Iterable[t.Any]) -> t.Iterator[tuple[t.Any, t.Any]]:
    """s -> (s0, s1), (s1, s2), (s2, s3), ..."""
    a, b = tee(iterable)
    next(b, None)
    return zip(a, b)


def chunkify(
    iterable: t.Iterable[t.Any], n: int, fillvalue: t.Any = None
) -> t.Iterator[list[t.Any]]:
    args = [iter(iterable)] * n
    for group in zip_longest(*args, fillvalue=fillvalue):
        yield [e for e in group if e is not None]


def _count_generator(reader: t.Callable[[int], bytes]) -> t.Iterator[bytes]:
    """Yield fixed-size byte chunks from `reader` until it is exhausted."""
    b = reader(1024 * 1024)
    while b:
        yield b
        b = reader(1024 * 1024)


def count_lines(filepath: Path) -> int:
    """Fast newline counter for text files."""
    with open(filepath, "rb") as fp:
        return sum(buffer.count(b"\n") for buffer in _count_generator(fp.read))


def parse_syllabic(syllabic_form: str) -> list[Syllable]:
    """Parse a phonetic syllabic form ("a b-k t") into a list of per-syllable phoneme lists."""
    return [syllable.split(" ") for syllable in syllabic_form.split("-")]


def check_syllabic(syllabic_form: str) -> str:
    """Return `syllabic_form` unchanged if it is canonical "a b-k t", else raise.

    Raises:
        ValueError: on empty syllables/phonemes, runs of spaces or spaces around "-".
    """
    if (
        not syllabic_form
        or "  " in syllabic_form
        or " -" in syllabic_form
        or "- " in syllabic_form
        or syllabic_form != syllabic_form.strip()
        or any(not syllable for syllable in syllabic_form.split("-"))
    ):
        raise ValueError(f"Malformed syllabic form: {syllabic_form!r}")
    return syllabic_form


def syllabic_to_phonetic(syllabic_form: str) -> str:
    """Drop syllable boundaries: "a b-k t" -> "a b k t"."""
    return syllabic_form.replace("-", " ")


def fmt_syllabic(syllables: list[Syllable]) -> str:
    """Inverse of `parse_syllabic`: join phoneme lists back into an "a b-k t" string."""
    return "-".join(" ".join(pho) for pho in syllables)


def parse_orthographic_syllab(input_str: str) -> list[OrthographicSyllab]:
    """Split an orthographic syllabic form ("ba-na-na") into its syllable strings."""
    return input_str.split("-")


def parse_fraction_str(value: str) -> Fraction:
    """Parse "0.5" / "1/2" / "5" / "1 1/2" into a Fraction.

    Raises:
        ValueError: if the string cannot be parsed.
        ZeroDivisionError: if the denominator is zero.
    """
    value = value.strip()
    if " " in value:
        parts = value.split()
        if len(parts) == 2 and "/" in parts[1]:
            return Fraction(int(parts[0])) + Fraction(parts[1])
    return Fraction(value)


def get_available_cpus() -> int:
    """CPUs available to this process, respecting cgroup/SLURM affinity.

    Raises:
        RuntimeError: if the CPU count cannot be determined.
    """
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        cpu_count = os.cpu_count()
        if cpu_count is None:
            raise RuntimeError("Cannot determine CPU count")
        return cpu_count


def resolve_workers(requested: int, reserve_for_main: int = 1) -> int:
    """Cap requested workers to available CPUs, reserving cores for the main process.

    Raises:
        ValueError: if the resolved count is < 1.
    """
    available = get_available_cpus()
    resolved = min(requested, available - reserve_for_main)
    if resolved < 1:
        raise ValueError(
            f"Resolved worker count is {resolved} "
            f"(available={available}, reserved={reserve_for_main}), must be >= 1"
        )
    return resolved


class PluginLoader:
    """Pickle-safe wrapper around an import string, loaded on demand per process.

    Raises:
        ModuleNotFoundError: if the module cannot be found at load time.
    """

    def __init__(self, module: str) -> None:
        self._import_name = module
        self.params: dict[str, t.Any] = {}

    def load(self) -> t.Any:
        """Import the wrapped module, apply stored `params`, and return it."""
        module = importlib.import_module(self._import_name)
        for key, value in self.params.items():
            setattr(module, key, value)
        return module


@contextmanager
def open_text(
    path: Path, encoding: str = "utf-8", errors: str = "replace"
) -> "collections.abc.Generator[t.TextIO]":
    """Open a possibly-compressed text file transparently (detected by suffix)."""
    suffix = path.suffix.lower()
    if suffix == ".zst":
        import zstandard

        with path.open("rb") as raw:
            reader = zstandard.ZstdDecompressor().stream_reader(raw)
            yield io.TextIOWrapper(reader, encoding=encoding, errors=errors)
    elif suffix in _STREAM_OPENERS:
        with _STREAM_OPENERS[suffix](
            path, "rt", encoding=encoding, errors=errors
        ) as handle:
            yield handle
    else:
        with path.open("r", encoding=encoding, errors=errors) as handle:
            yield handle
