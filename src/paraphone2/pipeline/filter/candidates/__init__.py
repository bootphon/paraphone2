from .commands import (
    EqualsPhoneticCommand,
    HomographeOrthographicCommand,
    HomophonesPhoneticCommand,
    LevenshteinOrthographicCommand,
    LevenshteinPhoneticCommand,
    MinCandidatesOrthographicCommand,
    MinCandidatesPhoneticCommand,
    NgramOrthographicCommand,
    NgramPhoneticCommand,
    RandomOrthographicCommand,
    RandomPairsOrthographicCommand,
    RandomPairsPhoneticCommand,
    RandomPhoneticCommand,
    RemoveDuplicatesOrthographicCommand,
    RemoveDuplicatesPhoneticCommand,
    WuggyHomophonesPhoneticCommand,
)

PHONETIC_FILTERS = [
    RandomPhoneticCommand,
    RandomPairsPhoneticCommand,
    EqualsPhoneticCommand,
    HomophonesPhoneticCommand,
    WuggyHomophonesPhoneticCommand,
    RemoveDuplicatesPhoneticCommand,
    LevenshteinPhoneticCommand,
    MinCandidatesPhoneticCommand,
    NgramPhoneticCommand,
]
ORTHOGRAPHIC_FILTERS = [
    RandomOrthographicCommand,
    HomographeOrthographicCommand,
    RemoveDuplicatesOrthographicCommand,
    LevenshteinOrthographicCommand,
    MinCandidatesOrthographicCommand,
    RandomPairsOrthographicCommand,
    NgramOrthographicCommand,
]
