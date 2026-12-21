import abc
import traceback
from datetime import datetime
from pathlib import Path

import yaml

from .utils import logger
from .workspace import Workspace


class BaseTask(abc.ABC):
    requires: list[str] = []
    creates: list[str] = []
    stats_subpath: Path | None = None

    def __init__(self) -> None:
        self._output_context: dict[str, str] = {}
        self._input_context: dict[str, str] = {}
        self._requirements_context: dict[str, str] = {}
        self.stats: dict = {}
        self._error_log_path: Path | None = None

    def check_requirements(self, workspace: Workspace) -> None:
        """Check that every `requires` path exists.

        Raises:
            FileNotFoundError: if a required file (or glob) is missing.
        """
        for path_template in self.requires:
            if "*" in path_template:
                found = list(
                    workspace.root_path.glob(
                        path_template.format(**self._input_context)
                    )
                )
                if not found:
                    raise FileNotFoundError(
                        f"Found no files for pattern {path_template}"
                    )
                for file_path in found:
                    logger.debug(f"Found required file {file_path}")
            else:
                file_path = workspace.root_path / Path(
                    path_template.format(**self._output_context)
                )
                if not file_path.exists():
                    raise FileNotFoundError(f"Requirement file {file_path} not found.")
                logger.debug(f"Found required file {file_path}")

    def check_output(self, workspace: Workspace) -> None:
        """Warn (not raise) for any `creates` path that is missing after run."""
        for path_template in self.creates:
            if "*" in path_template:
                found = list(
                    workspace.root_path.glob(
                        path_template.format(**self._output_context)
                    )
                )
                if not found:
                    logger.warning(
                        f"Found no created files for pattern {path_template}"
                    )
                for file_path in found:
                    logger.debug(f"Created file {file_path}")
            else:
                file_path = workspace.root_path / Path(
                    path_template.format(**self._output_context)
                )
                if file_path.exists():
                    logger.debug(f"Created file {file_path}")
                else:
                    logger.warning(f"File {file_path} was not created.")

    def outputs_exist(self, workspace: Workspace) -> bool:
        """True if every declared `creates` path already exists.

        Same templating/globbing as `check_output`. The command layer uses this to skip a task on
        re-run unless `--force` is given, so tasks that append (rather than overwrite) aren't
        duplicated. A task that declares no outputs always runs (returns False).
        """
        if not self.creates:
            return False
        for path_template in self.creates:
            resolved = path_template.format(**self._output_context)
            if "*" in path_template:
                if not list(workspace.root_path.glob(resolved)):
                    return False
            elif not (workspace.root_path / Path(resolved)).exists():
                return False
        return True

    def _resolve_paths(self, workspace: Workspace, templates: list[str]) -> list[Path]:
        """Existing paths for `templates` (globs expanded), formatted with the task's contexts."""
        context = {**self._input_context, **self._output_context}
        paths: list[Path] = []
        for path_template in templates:
            resolved = path_template.format(**context)
            if "*" in resolved:
                paths.extend(workspace.root_path.glob(resolved))
            elif (workspace.root_path / resolved).exists():
                paths.append(workspace.root_path / resolved)
        return paths

    def stale_outputs(self, workspace: Workspace) -> tuple[Path, Path] | None:
        """(newest input, oldest output) if an input is newer than an output, else None.

        Compares modification times of the declared `requires` and `creates` paths only: inputs a
        task reads without declaring them, and changed arguments, are not detected.
        """
        inputs = self._resolve_paths(workspace, self.requires)
        outputs = self._resolve_paths(workspace, self.creates)
        if not inputs or not outputs:
            return None
        newest_input = max(inputs, key=lambda p: p.stat().st_mtime)
        oldest_output = min(outputs, key=lambda p: p.stat().st_mtime)
        if newest_input.stat().st_mtime > oldest_output.stat().st_mtime:
            return newest_input, oldest_output
        return None

    def write_stats(self, workspace: Workspace) -> None:
        if self.stats_subpath is None:
            return
        out_path = workspace.stats / self.stats_subpath
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w") as stats_file:
            yaml.safe_dump(self.stats, stats_file)

    def _init_error_log_path(self, workspace: Workspace) -> None:
        logs_dir = workspace.logs / "errors"
        logs_dir.mkdir(parents=True, exist_ok=True)
        self._error_log_path = (
            logs_dir / f"{type(self).__name__}_{datetime.now().isoformat()}.log"
        )

    def record_error(
        self, message: str, workspace: Workspace, exc: BaseException | None = None
    ) -> None:
        logger.warning(message)
        if self._error_log_path is None:
            self._init_error_log_path(workspace)
        with self._error_log_path.open("a") as f:  # type: ignore[union-attr]
            f.write(f"[{datetime.now().isoformat()}] {message}\n")
            if exc is not None:
                f.write(
                    "".join(
                        traceback.format_exception(type(exc), exc, exc.__traceback__)
                    )
                )
                f.write("\n")

    def run(self, workspace: Workspace) -> None:
        """Execute the task. Overridden by every concrete task."""
