import importlib.metadata
import sys
from argparse import ArgumentParser, Namespace

from .task import BaseTask
from .utils import logger, setup_file_handler
from .workspace import Workspace


class BaseCommand:
    COMMAND = "command"
    DESCRIPTION = "Command description"

    @classmethod
    def init_parser(cls, parser: ArgumentParser) -> None:
        pass

    @classmethod
    def wire_parser(cls, parser: ArgumentParser) -> None:
        """Register this command on `parser`: a shared --force flag for leaf commands, then the
        command-specific arguments. Groups only wire their subcommands (no --force of their own).
        """
        if not issubclass(cls, CommandGroup):
            parser.add_argument(
                "--force",
                action="store_true",
                help="Re-run even if the task's output files already exist",
            )
        cls.init_parser(parser)

    @classmethod
    def run_task(
        cls, task: BaseTask, workspace: Workspace, force: bool = False
    ) -> None:
        if not force and task.outputs_exist(workspace):
            stale = task.stale_outputs(workspace)
            if stale is not None:
                newest_input, oldest_output = stale
                logger.warning(
                    f"{task.__class__.__name__}: skipped, but its output {oldest_output} is "
                    f"older than its input {newest_input}; it may be stale "
                    f"(use --force to re-create it)."
                )
                return
            logger.info(
                f"{task.__class__.__name__}: output files already exist; "
                f"skipping (use --force to re-create them)."
            )
            return

        logger.debug(f"Checking requirements for task {task.__class__.__name__}")
        task.check_requirements(workspace)
        logger.info(f"Running task {task.__class__.__name__}")
        task.run(workspace)
        logger.debug(f"Checking output for task {task.__class__.__name__}")
        task.check_output(workspace)
        if task.stats:
            logger.debug(f"Writing stats for task {task.__class__.__name__}")
            task.write_stats(workspace)

    @classmethod
    def build_task(
        cls, args: Namespace, workspace: Workspace
    ) -> BaseTask | list[BaseTask]:
        """Overridden by child classes; called by `main`."""
        raise NotImplementedError

    @classmethod
    def main(cls, args: Namespace) -> None:
        workspace = Workspace(args.workspace_path)
        setup_file_handler(cls.COMMAND, workspace.logs / "outputs")
        force = getattr(args, "force", False)
        tasks = cls.build_task(args, workspace)
        if isinstance(tasks, BaseTask):
            tasks = [tasks]
        for task in tasks:
            cls.run_task(task, workspace, force=force)
        with open(workspace.logs / "commands.log", "a") as cmds_file:
            cmds_file.write(" ".join(sys.argv[1:]) + "\n")


def _discover_plugin_commands(group: str) -> list[type[BaseCommand]]:
    """Command classes contributed by installed plugins via the `group` entry-point group.

    A plugin that fails to import, or doesn't expose a BaseCommand subclass, is skipped with a
    warning — third-party code must never break paraphone's own CLI.
    """
    commands: list[type[BaseCommand]] = []
    for entry in importlib.metadata.entry_points(group=group):
        try:
            command = entry.load()
        except Exception as err:  # noqa: BLE001 — a broken plugin must not kill the CLI
            logger.warning(f"skipping {group} plugin {entry.name!r}: {err}")
            continue
        if not (isinstance(command, type) and issubclass(command, BaseCommand)):
            logger.warning(
                f"{group} plugin {entry.name!r} is not a BaseCommand subclass; skipping"
            )
            continue
        commands.append(command)
    return commands


class CommandGroup(BaseCommand):
    SUBCOMMANDS: list[type[BaseCommand]]
    PLUGIN_GROUP: str | None = (
        None  # entry-point group for plugin-contributed subcommands
    )

    @classmethod
    def _subcommands(cls) -> list[type[BaseCommand]]:
        """Static SUBCOMMANDS + installed-plugin commands (a built-in wins a COMMAND clash)."""
        commands = list(cls.SUBCOMMANDS)
        if cls.PLUGIN_GROUP is not None:
            taken = {command.COMMAND for command in commands}
            for command in _discover_plugin_commands(cls.PLUGIN_GROUP):
                if command.COMMAND in taken:
                    logger.warning(
                        f"plugin command {command.COMMAND!r} shadows a built-in in "
                        f"{cls.PLUGIN_GROUP}; skipping"
                    )
                    continue
                taken.add(command.COMMAND)
                commands.append(command)
        return commands

    @classmethod
    def init_parser(cls, parser: ArgumentParser) -> None:
        subparsers = parser.add_subparsers()
        for command in cls._subcommands():
            subparser = subparsers.add_parser(command.COMMAND)
            subparser.set_defaults(
                func=command.main, command_class=command, subparser=subparser
            )
            command.wire_parser(subparser)

    @classmethod
    def build_task(
        cls, args: Namespace, workspace: Workspace
    ) -> BaseTask | list[BaseTask]:
        raise NotImplementedError
