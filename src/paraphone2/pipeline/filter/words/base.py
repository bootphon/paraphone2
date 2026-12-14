import shutil
from pathlib import Path

from paraphone2.core import BaseTask, Workspace, WuggyForm
from paraphone2.core.utils import logger
from paraphone2.pipeline.filter.base import FilterTask, last_step, step_path


def word_list_path(
    workspace: Workspace, form: WuggyForm, step: int | None = None
) -> Path:
    """The word list wuggy should generate from.

    With `step`, the exact `filter words` step of that number (raises if absent). Without,
    the last step, or the raw syllabification when the chain hasn't been seeded.
    """
    filtered_dir = workspace.filtered_words_dir(form)
    if step is not None:
        return step_path(filtered_dir, step, "words")
    try:
        src, _ = last_step(filtered_dir, "words")
        return src
    except FileNotFoundError:
        return workspace.syllabified / f"{form}.csv"


class WordFilterTask(FilterTask):
    """Base pre-generation word filter: a `FilterTask` on the `filtered_words/<form>` chain."""

    step_prefix = "words"

    def filtered_dir(self, workspace: Workspace) -> Path:
        return workspace.filtered_words_dir(self.form)


class WordPhoneticFilterTask(WordFilterTask):
    @property
    def form(self) -> WuggyForm:
        return "phonetic"


class WordOrthographicFilterTask(WordFilterTask):
    @property
    def form(self) -> WuggyForm:
        return "orthographic"


class InitWordFilterTask(BaseTask):
    """Seed words_0.csv from the syllabification (resets the word-filter step chain)."""

    creates = ["generated/filtered_words/{form}/words_0.csv"]

    def __init__(self, form: WuggyForm) -> None:
        super().__init__()
        self.form = form
        self._output_context = {"form": form}
        self.requires = [f"generated/syllabified/{form}.csv"]

    def run(self, workspace: Workspace) -> None:
        filtered_dir = workspace.filtered_words_dir(self.form)  # pyright: ignore[reportArgumentType]
        shutil.rmtree(filtered_dir, ignore_errors=True)
        filtered_dir.mkdir(parents=True)
        shutil.copyfile(
            workspace.syllabified / f"{self.form}.csv",
            filtered_dir / "words_0.csv",
        )
        logger.info(f"Seeded {self.form} word filtering -> words_0.csv")
