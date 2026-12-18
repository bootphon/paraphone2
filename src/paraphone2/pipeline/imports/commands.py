from argparse import ArgumentParser, Namespace
from pathlib import Path

from paraphone2.core import BaseCommand, BaseTask, CommandGroup, Workspace

from .language import ImportLanguageTask
from .tasks import (
    CorpusImportTask,
    ImportGoogleSpeakCredentials,
    JsonlImportTask,
    WordsImportTask,
)


class ImportCorpusCommand(BaseCommand):
    COMMAND = "corpus"
    DESCRIPTION = "Import a raw-text corpus as a named dataset"

    @classmethod
    def init_parser(cls, parser: ArgumentParser) -> None:
        parser.add_argument("name", help="Dataset name (key in config.datasets)")
        parser.add_argument("dataset_path", type=Path, help="Path to the corpus root")
        parser.add_argument("--glob", help="Glob for text files (default **/*.txt)")
        parser.add_argument("--exclude", nargs="*", help="Glob patterns to exclude")
        parser.add_argument(
            "--id-regex", dest="id_regex", help="Regex to extract file id from stem"
        )
        import_style = parser.add_mutually_exclusive_group()
        import_style.add_argument("--copy", action="store_true")
        import_style.add_argument("--symlink", action="store_true")

    @classmethod
    def build_task(
        cls, args: Namespace, workspace: Workspace
    ) -> BaseTask | list[BaseTask]:
        return CorpusImportTask(
            name=args.name,
            source_path=args.dataset_path,
            glob=args.glob,
            exclude=args.exclude,
            id_regex=args.id_regex,
            copy=args.copy,
        )


class ImportWordsCommand(BaseCommand):
    COMMAND = "words"
    DESCRIPTION = "Import a precomputed word+frequency dataset"

    @classmethod
    def init_parser(cls, parser: ArgumentParser) -> None:
        parser.add_argument("name", help="Dataset name (key in config.datasets)")
        parser.add_argument("dataset_path", type=Path, help="Path to the words csv")
        parser.add_argument(
            "--word-col", dest="word_col", help="Word column (default 'word')"
        )
        parser.add_argument(
            "--count-col", dest="count_col", help="Count column (default 'count')"
        )
        parser.add_argument("--separator", help="Column separator (default tab)")

    @classmethod
    def build_task(
        cls, args: Namespace, workspace: Workspace
    ) -> BaseTask | list[BaseTask]:
        return WordsImportTask(
            name=args.name,
            source_path=args.dataset_path,
            word_col=args.word_col,
            count_col=args.count_col,
            separator=args.separator,
        )


class ImportJsonlCommand(BaseCommand):
    COMMAND = "jsonl"
    DESCRIPTION = (
        "Import a JSON-Lines transcript corpus ({fileid, transcript} per line)"
    )

    @classmethod
    def init_parser(cls, parser: ArgumentParser) -> None:
        parser.add_argument("name", help="Dataset name (key in config.datasets)")
        parser.add_argument(
            "dataset_path", type=Path, help="Path to the .jsonl[.zst/.gz/…] file"
        )
        parser.add_argument(
            "--text-field",
            dest="text_field",
            help="JSON field with the text (default 'transcript')",
        )
        parser.add_argument(
            "--id-field",
            dest="id_field",
            help="JSON field with the per-text id (default 'fileid')",
        )

    @classmethod
    def build_task(
        cls, args: Namespace, workspace: Workspace
    ) -> BaseTask | list[BaseTask]:
        return JsonlImportTask(
            name=args.name,
            source_path=args.dataset_path,
            text_field=args.text_field,
            id_field=args.id_field,
        )


class ImportGoogleTTSCredentialCommand(BaseCommand):
    COMMAND = "tts-credentials"
    DESCRIPTION = "Import the Google TTS credentials JSON"

    @classmethod
    def init_parser(cls, parser: ArgumentParser) -> None:
        parser.add_argument(
            "json_path", type=Path, help="Path to the JSON credentials file"
        )

    @classmethod
    def build_task(
        cls, args: Namespace, workspace: Workspace
    ) -> BaseTask | list[BaseTask]:
        return ImportGoogleSpeakCredentials(args.json_path)


class ImportLanguageCommand(BaseCommand):
    COMMAND = "language"
    DESCRIPTION = "Import a paraphone_languages pack (<lang>.yaml + dict.csv)"

    @classmethod
    def init_parser(cls, parser: ArgumentParser) -> None:
        parser.add_argument(
            "pack_path",
            type=Path,
            help="Path to a paraphone_languages compatible pack",
        )
        parser.add_argument(
            "--copy",
            action="store_true",
            dest="copy_extras",
            help="hard-copy pack extras into the workspace instead of symlinking",
        )

    @classmethod
    def build_task(
        cls, args: Namespace, workspace: Workspace
    ) -> BaseTask | list[BaseTask]:
        return ImportLanguageTask(
            pack_path=args.pack_path, copy_extras=args.copy_extras
        )


class ImportCommand(CommandGroup):
    COMMAND = "import"
    DESCRIPTION = "Import data into the workspace"
    PLUGIN_GROUP = "paraphone2.import"
    SUBCOMMANDS = [
        ImportLanguageCommand,
        ImportCorpusCommand,
        ImportJsonlCommand,
        ImportWordsCommand,
        ImportGoogleTTSCredentialCommand,
    ]
