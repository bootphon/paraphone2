from argparse import ArgumentParser, Namespace

from paraphone2.core import BaseCommand, BaseTask, Workspace

from .tasks import WorkspaceInitTask


class WorkspaceInitCommand(BaseCommand):
    COMMAND = "init"
    DESCRIPTION = "Initialize a workspace directory"

    @classmethod
    def init_parser(cls, parser: ArgumentParser) -> None:
        parser.add_argument(
            "-l",
            "--lang",
            type=str,
            default="fr",
            choices=["en", "fr"],
            help="Language for the fake-words generation project",
        )

    @classmethod
    def build_task(
        cls, args: Namespace, workspace: Workspace
    ) -> BaseTask | list[BaseTask]:
        return WorkspaceInitTask(args.lang)
