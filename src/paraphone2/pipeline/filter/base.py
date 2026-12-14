import abc
import re
import shutil
import typing as t
from pathlib import Path

import polars as pl

from paraphone2.core import BaseTask, Workspace, WuggyForm
from paraphone2.core.utils import logger


def _steps(filtered_dir: Path, prefix: str) -> list[tuple[Path, int]]:
    """All (path, N) step files named `<prefix>_N[...].csv` in `filtered_dir`."""
    step_re = re.compile(rf"{prefix}_(\d+)(?:_.+)?\.csv")
    return [
        (p, int(m.group(1)))
        for p in filtered_dir.iterdir()
        if (m := step_re.match(p.name))
    ]


def last_step(filtered_dir: Path, prefix: str = "candidates") -> tuple[Path, int]:
    """Return (path, N) of the highest-numbered `<prefix>_N` file.

    Raises:
        FileNotFoundError: if the filtering chain hasn't been seeded (`init` not run).
    """
    steps = _steps(filtered_dir, prefix)
    if not steps:
        raise FileNotFoundError(
            f"no {prefix}_*.csv in {filtered_dir}; run the `init` subcommand first"
        )
    return max(steps, key=lambda s: s[1])


def step_path(filtered_dir: Path, step: int, prefix: str = "candidates") -> Path:
    """Return the path of step number `step` in the chain.

    Raises:
        FileNotFoundError: if no `<prefix>_<step>[...].csv` exists in `filtered_dir`.
    """
    for path, n in _steps(filtered_dir, prefix):
        if n == step:
            return path
    raise FileNotFoundError(
        f"no {prefix}_{step} step in {filtered_dir}; run the `init`/filter subcommands first"
    )


class FilterTask(BaseTask, abc.ABC):
    """Base candidate filter: read the latest step, apply, write the next step.

    A concrete filter sets `step_name` and implements either `get_expression` (a vectorised
    polars boolean Expr) or `keep_row` (a per-row predicate). Filters that reshape rather than
    drop rows (e.g. scoring) override `transform`. `form` is fixed by the Phonetic/Orthographic
    base below.
    """

    step_name: str
    step_prefix: str = "candidates"

    @property
    @abc.abstractmethod
    def form(self) -> WuggyForm: ...

    def filtered_dir(self, workspace: Workspace) -> Path:
        """Directory holding this filter's step chain (candidates by default)."""
        return workspace.filtered_candidates_dir(self.form)

    def get_expression(self, workspace: Workspace, df: pl.DataFrame) -> pl.Expr | None:
        """A boolean Expr selecting rows to keep, or None to fall back to `keep_row`."""
        return None

    def keep_row(self, row: dict[str, t.Any]) -> bool:
        raise NotImplementedError

    def transform(self, df: pl.DataFrame, workspace: Workspace) -> pl.DataFrame:
        expr = self.get_expression(workspace, df)
        if expr is not None:
            return df.filter(expr)
        mask = [self.keep_row(row) for row in df.iter_rows(named=True)]
        return df.filter(pl.Series(mask))

    def run(self, workspace: Workspace) -> None:
        filtered_dir = self.filtered_dir(workspace)
        src, step_id = last_step(filtered_dir, self.step_prefix)

        df = pl.read_csv(src, separator="\t")
        result = self.transform(df, workspace)
        dest = filtered_dir / f"{self.step_prefix}_{step_id + 1}_{self.step_name}.csv"
        result.write_csv(dest, separator="\t", include_header=True)
        self.stats = {"in": len(df), "out": len(result)}
        pct = (len(result) / len(df)) if len(df) else 0.0
        logger.info(
            f"[{self.form}/{self.step_name}] kept {len(result)}/{len(df)} "
            f"({pct:.0%}) -> {dest.name}"
        )


class PhoneticFilterTask(FilterTask, abc.ABC):
    @property
    def form(self) -> WuggyForm:
        return "phonetic"


class OrthographicFilterTask(FilterTask, abc.ABC):
    @property
    def form(self) -> WuggyForm:
        return "orthographic"


class InitFilterTask(BaseTask):
    """Seed candidates_0.csv from the wuggy candidates (resets the step chain)."""

    creates = ["generated/filtered_candidates/{form}/candidates_0.csv"]

    def __init__(self, form: WuggyForm) -> None:
        super().__init__()
        self.form = form
        self._output_context = {"form": form}
        self.requires = [f"generated/candidates/{form}.csv"]

    def run(self, workspace: Workspace) -> None:
        filtered_dir = workspace.filtered_candidates_dir(self.form)  # pyright: ignore[reportArgumentType]
        shutil.rmtree(filtered_dir, ignore_errors=True)
        filtered_dir.mkdir(parents=True)
        shutil.copyfile(
            workspace.candidates / f"{self.form}.csv",
            filtered_dir / "candidates_0.csv",
        )
        logger.info(f"Seeded {self.form} candidate filtering -> candidates_0.csv")
