from paraphone2.core import CommandGroup

from .pos_mapper.commands import PosMapCommand


class ExtrasCommand(CommandGroup):
    COMMAND = "extras"
    DESCRIPTION = "Isolated, rarely-run utilities (built-in + installed plugins)"
    PLUGIN_GROUP = "paraphone2.extras"
    SUBCOMMANDS = [PosMapCommand]
