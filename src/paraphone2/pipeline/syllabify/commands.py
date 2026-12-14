from argparse import ArgumentParser, Namespace

from paraphone2.core import BaseCommand, BaseTask, Workspace

from .tasks import OrthographicSyllabifyTask, PhoneticSyllabifyTask


class SyllabifyCommand(BaseCommand):
    COMMAND = "syllabify"
    DESCRIPTION = "Syllabify word forms (phonetic or orthographic)"

    @classmethod
    def init_parser(cls, parser: ArgumentParser) -> None:
        mode = parser.add_mutually_exclusive_group()
        mode.add_argument(
            "--phonetic", action="store_const", const="phonetic", dest="mode"
        )
        mode.add_argument(
            "--orthographic", action="store_const", const="orthographic", dest="mode"
        )
        parser.set_defaults(mode="phonetic")

        source = parser.add_mutually_exclusive_group()
        source.add_argument(
            "--dict-only",
            action="store_const",
            const=True,
            dest="dict_only",
            help="Drop words absent from the dictionary (overrides config)",
        )
        source.add_argument(
            "--fallback",
            action="store_const",
            const=False,
            dest="dict_only",
            help="Syllabify dictionary-missing words algorithmically (overrides config)",
        )
        parser.set_defaults(dict_only=None)

    @classmethod
    def build_task(
        cls, args: Namespace, workspace: Workspace
    ) -> BaseTask | list[BaseTask]:
        dict_only = workspace.dict_only if args.dict_only is None else args.dict_only
        if args.mode == "orthographic":
            return OrthographicSyllabifyTask(dict_only=dict_only)
        return PhoneticSyllabifyTask(dict_only=dict_only)
