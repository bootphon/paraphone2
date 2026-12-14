from argparse import Namespace

from paraphone2.core import BaseCommand, BaseTask, CommandGroup, Workspace

from .base import InitFilterTask
from .candidates import ORTHOGRAPHIC_FILTERS, PHONETIC_FILTERS
from .words import ORTHOGRAPHIC_WORD_FILTERS, PHONETIC_WORD_FILTERS
from .words.base import InitWordFilterTask


class _InitPhoneticCommand(BaseCommand):
    COMMAND = "init"
    DESCRIPTION = "Seed phonetic candidate filtering from the wuggy candidates"

    @classmethod
    def build_task(cls, args: Namespace, workspace: Workspace) -> BaseTask:
        return InitFilterTask("phonetic")


class _InitOrthographicCommand(BaseCommand):
    COMMAND = "init"
    DESCRIPTION = "Seed orthographic candidate filtering from the wuggy candidates"

    @classmethod
    def build_task(cls, args: Namespace, workspace: Workspace) -> BaseTask:
        return InitFilterTask("orthographic")


class FilterCandidatesPhoneticCommand(CommandGroup):
    COMMAND = "phonetic"
    DESCRIPTION = "Filter phonetic candidates"
    PLUGIN_GROUP = "paraphone2.filter.candidates.phonetic"
    SUBCOMMANDS = [
        _InitPhoneticCommand,
        *PHONETIC_FILTERS,
    ]  # per-filter proposals append here


class FilterCandidatesOrthographicCommand(CommandGroup):
    COMMAND = "orthographic"
    DESCRIPTION = "Filter orthographic candidates"
    PLUGIN_GROUP = "paraphone2.filter.candidates.orthographic"
    SUBCOMMANDS = [
        _InitOrthographicCommand,
        *ORTHOGRAPHIC_FILTERS,
    ]  # per-filter proposals append here


class FilterCandidatesCommand(CommandGroup):
    COMMAND = "candidates"
    DESCRIPTION = "Filter generated candidates"
    SUBCOMMANDS = [
        FilterCandidatesPhoneticCommand,
        FilterCandidatesOrthographicCommand,
    ]


class _InitWordsPhoneticCommand(BaseCommand):
    COMMAND = "init"
    DESCRIPTION = "Seed phonetic word filtering from the phonetic syllabification"

    @classmethod
    def build_task(cls, args: Namespace, workspace: Workspace) -> BaseTask:
        return InitWordFilterTask("phonetic")


class _InitWordsOrthographicCommand(BaseCommand):
    COMMAND = "init"
    DESCRIPTION = (
        "Seed orthographic word filtering from the orthographic syllabification"
    )

    @classmethod
    def build_task(cls, args: Namespace, workspace: Workspace) -> BaseTask:
        return InitWordFilterTask("orthographic")


class FilterWordsPhoneticCommand(CommandGroup):
    COMMAND = "phonetic"
    DESCRIPTION = "Filter the phonetic word list before generation"
    PLUGIN_GROUP = "paraphone2.filter.words.phonetic"
    SUBCOMMANDS = [
        _InitWordsPhoneticCommand,
        *PHONETIC_WORD_FILTERS,
    ]  # per-filter proposals append here


class FilterWordsOrthographicCommand(CommandGroup):
    COMMAND = "orthographic"
    DESCRIPTION = "Filter the orthographic word list before generation"
    PLUGIN_GROUP = "paraphone2.filter.words.orthographic"
    SUBCOMMANDS = [
        _InitWordsOrthographicCommand,
        *ORTHOGRAPHIC_WORD_FILTERS,
    ]  # per-filter proposals append here


class FilterWordsCommand(CommandGroup):
    COMMAND = "words"
    DESCRIPTION = "Filter the word list before generation"
    SUBCOMMANDS = [
        FilterWordsPhoneticCommand,
        FilterWordsOrthographicCommand,
    ]


class FilterCommand(CommandGroup):
    COMMAND = "filter"
    DESCRIPTION = "Data Filtering"
    SUBCOMMANDS = [FilterCandidatesCommand, FilterWordsCommand]
