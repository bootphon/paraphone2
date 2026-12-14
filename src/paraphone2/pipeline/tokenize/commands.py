from argparse import Namespace

from paraphone2.core import BaseCommand, BaseTask, Workspace
from paraphone2.pipeline.tokenize.tasks import TokenizeTask


class TokenizeCommand(BaseCommand):
    COMMAND = "tokenize"
    DESCRIPTION = "Tokenize all registered datasets into generated/tokenized/"

    @classmethod
    def build_task(
        cls, args: Namespace, workspace: Workspace
    ) -> BaseTask | list[BaseTask]:
        return TokenizeTask()
