from argparse import ArgumentParser, Namespace

from paraphone2.core import BaseCommand, BaseTask, Workspace

from .tasks import PhonemizeTask


class PhonemizeCommand(BaseCommand):
    COMMAND = "phonemize"
    DESCRIPTION = "Phonemize the tokenized dataset"

    @classmethod
    def init_parser(cls, parser: ArgumentParser) -> None:
        mode = parser.add_mutually_exclusive_group()
        mode.add_argument(
            "--dict-only",
            action="store_const",
            const=True,
            dest="dict_only",
            help="Drop words absent from the dictionary (overrides config)",
        )
        mode.add_argument(
            "--fallback",
            action="store_const",
            const=False,
            dest="dict_only",
            help="Phonemize dictionary-missing words with espeak (overrides config)",
        )
        parser.set_defaults(dict_only=None)

    @classmethod
    def build_task(
        cls, args: Namespace, workspace: Workspace
    ) -> BaseTask | list[BaseTask]:
        dict_only = workspace.dict_only if args.dict_only is None else args.dict_only
        return PhonemizeTask(dict_only=dict_only)
