import typing as t
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import yaml

WuggyForm = t.Literal["phonetic", "orthographic"]


@dataclass
class Workspace:
    root_path: Path

    @cached_property
    def config(self) -> dict:
        return yaml.safe_load((self.root_path / "config.yml").read_text())

    def write_config(self, config: dict) -> None:
        """Persist config.yml and invalidate the cached `config` property."""
        (self.root_path / "config.yml").write_text(yaml.safe_dump(config))
        self.__dict__.pop("config", None)

    @property
    def lang(self) -> str:
        return self.config["lang"]

    @property
    def dict_only(self) -> bool:
        """Natural pre-filtering: drop words absent from the dictionary instead of falling back.

        Defaults to True for workspaces created before this key was written at init.
        """
        return self.config.get("dict_only", True)

    # --- imported/ (external inputs) ---
    @property
    def imported(self) -> Path:
        return self.root_path / "imported"

    @property
    def imported_datasets(self) -> Path:
        return self.imported / "datasets"

    @property
    def language_pack(self) -> Path:
        return self.imported / "language_pack"

    @property
    def references(self) -> Path:
        return self.imported / "references"

    @property
    def credentials(self) -> Path:
        return self.imported / "credentials"

    # --- generated/ (pipeline output) ---
    @property
    def generated(self) -> Path:
        return self.root_path / "generated"

    @property
    def word2pos(self) -> Path:
        """Optional word -> UPOS map built by `extras pos-map`; consumed by the POS filter."""
        return self.generated / "word2pos.json"

    @property
    def tokenized(self) -> Path:
        return self.generated / "tokenized"

    @property
    def phonemized(self) -> Path:
        return self.generated / "phonemized"

    @property
    def syllabified(self) -> Path:
        return self.generated / "syllabified"

    @property
    def wuggy(self) -> Path:
        return self.generated / "wuggy"

    @property
    def candidates(self) -> Path:
        return self.generated / "candidates"

    @property
    def filtered_candidates(self) -> Path:
        return self.generated / "filtered_candidates"

    def filtered_candidates_dir(self, form: WuggyForm) -> Path:
        return self.filtered_candidates / form

    @property
    def filtered_words(self) -> Path:
        return self.generated / "filtered_words"

    def filtered_words_dir(self, form: WuggyForm) -> Path:
        return self.filtered_words / form

    def wuggy_dir(self, form: WuggyForm, lang: str | None = None) -> Path:
        return self.wuggy / f"{form}_{lang or self.lang}"

    def wuggy_filtered(self, form: WuggyForm, lang: str | None = None) -> Path:
        return self.wuggy_dir(form, lang) / "filtered"

    def wuggy_ngram(self, form: WuggyForm, lang: str | None = None) -> Path:
        return self.wuggy_filtered(form, lang) / "ngram"

    def wuggy_annealing(self, form: WuggyForm, lang: str | None = None) -> Path:
        return self.wuggy_dir(form, lang) / "simulated_annealing"

    @property
    def synth(self) -> Path:
        return self.generated / "synth"

    @property
    def packaged(self) -> Path:
        return self.generated / "packaged"

    # --- meta (workspace root) ---
    @property
    def logs(self) -> Path:
        return self.root_path / "logs"

    @property
    def stats(self) -> Path:
        return self.root_path / "stats"

    @property
    def plots(self) -> Path:
        return self.root_path / "plots"
