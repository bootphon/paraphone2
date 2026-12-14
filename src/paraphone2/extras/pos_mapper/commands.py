from argparse import Namespace

from paraphone2.core import BaseCommand, BaseTask, Workspace

from .tasks import PosMapTask


class PosMapCommand(BaseCommand):
    COMMAND = "pos-map"
    DESCRIPTION = (
        "Tag the corpus with spaCy -> generated/word2pos.json (for the POS filter)"
    )

    @classmethod
    def build_task(cls, args: Namespace, workspace: Workspace) -> BaseTask:
        return PosMapTask()
