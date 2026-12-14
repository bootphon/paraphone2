from paraphone2.core.utils import Phoneme

FoldingMap = dict[tuple[Phoneme, ...], tuple[Phoneme, ...]]


class Folding:
    """Greedy longest-match phoneme folding to the common inventory (runtime side)."""

    def __init__(self, mapping: FoldingMap) -> None:
        self._mapping = mapping
        by_len: dict[int, set[tuple[Phoneme, ...]]] = {}
        for key in mapping:
            by_len.setdefault(len(key), set()).add(key)
        self._by_len = sorted(by_len.items(), key=lambda kv: kv[0], reverse=True)

    @classmethod
    def from_mapping(cls, mapping: dict[str, str]) -> "Folding":
        """Build folding rules from an inline espeak->IPA map (space-separated multi-phoneme values)."""
        folding: FoldingMap = {}
        for orig, ipa in mapping.items():
            folding[tuple(orig.split(" "))] = tuple(
                pho for pho in ipa.split(" ") if pho != ""
            )
        return cls(folding)

    def fold(self, phones: list[Phoneme]) -> list[Phoneme]:
        """Fold a phoneme sequence.

        Raises:
            ValueError: if a prefix matches no folding rule.
        """
        remaining = list(phones)
        folded: list[Phoneme] = []
        while remaining:
            for size, candidates in self._by_len:
                head = tuple(remaining[:size])
                if head in candidates:
                    folded.extend(self._mapping[head])
                    remaining = remaining[size:]
                    break
            else:
                raise ValueError(f"cannot fold {phones}, stuck at {remaining}")
        return folded
