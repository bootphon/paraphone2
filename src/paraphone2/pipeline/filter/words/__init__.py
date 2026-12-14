from paraphone2.core import BaseCommand

from .commands import (
    FrequencyOrthographicWordCommand,
    FrequencyPhoneticWordCommand,
    LengthOrthographicWordCommand,
    LengthPhoneticWordCommand,
    PhonemeScorePhoneticWordCommand,
    POSOrthographicWordCommand,
    POSPhoneticWordCommand,
)

PHONETIC_WORD_FILTERS: list[type[BaseCommand]] = [
    POSPhoneticWordCommand,
    LengthPhoneticWordCommand,
    FrequencyPhoneticWordCommand,
    PhonemeScorePhoneticWordCommand,
]
ORTHOGRAPHIC_WORD_FILTERS: list[type[BaseCommand]] = [
    POSOrthographicWordCommand,
    LengthOrthographicWordCommand,
    FrequencyOrthographicWordCommand,
]
