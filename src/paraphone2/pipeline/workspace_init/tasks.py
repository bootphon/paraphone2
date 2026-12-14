import yaml

from paraphone2.core import BaseTask, Workspace


class WorkspaceInitTask(BaseTask):
    """Create the workspace skeleton (imported/ + generated/ tree) and write config.yml."""

    creates = [
        "config.yml",
        "logs/outputs/",
        "logs/commands.log",
        "stats/",
        "plots/",
        "imported/datasets/",
        "imported/language_pack/",
        "imported/references/",
        "imported/credentials/",
        "generated/tokenized/",
        "generated/phonemized/",
        "generated/syllabified/",
        "generated/wuggy/",
        "generated/candidates/",
        "generated/filtered_candidates/",
        "generated/synth/",
        "generated/packaged/",
        "generated/filtered_words/",
    ]

    def __init__(self, language: str = "fr") -> None:
        super().__init__()
        self.lang = language

    def run(self, workspace: Workspace) -> None:
        workspace.root_path.mkdir(parents=True, exist_ok=True)

        for directory in (
            workspace.logs / "outputs",
            workspace.stats,
            workspace.plots,
            workspace.imported_datasets,
            workspace.language_pack,
            workspace.references,
            workspace.credentials,
            workspace.tokenized,
            workspace.phonemized,
            workspace.syllabified,
            workspace.wuggy,
            workspace.candidates,
            workspace.filtered_candidates,
            workspace.synth,
            workspace.filtered_words,
            workspace.packaged,
        ):
            directory.mkdir(parents=True, exist_ok=True)

        (workspace.logs / "commands.log").touch(exist_ok=True)

        (workspace.root_path / "config.yml").write_text(
            yaml.safe_dump({"lang": self.lang, "dict_only": True})
        )
