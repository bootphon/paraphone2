import csv
import random
from pathlib import Path

from wuggy.utilities.bigramchain import BigramChain

from .plugin import ParaphoneLanguagePlugin


class WuggyGenerator:
    """Wuggy's search over one lexicon file, run with the loop of the original paraphone.

    Non-words have as many syllables as the word, and as many phonemes in each onset, nucleus
    and coda. The search starts with the transitions about as frequent as those of the word, then
    widens. Unlike wuggy's `generate_classic`, nothing is required of the overlap with the word:
    its exact 2/3 means about one edit per syllable.
    """

    def __init__(
        self,
        lexicon_path: Path,
        plugin: ParaphoneLanguagePlugin,
        num_candidates: int = 10,
        seed: int = 4577,
    ) -> None:
        self.plugin = plugin
        self.num_candidates = num_candidates
        self.seed = seed
        with open(lexicon_path, encoding="utf-8", newline="") as file:
            rows = csv.reader(file, delimiter="\t", quoting=csv.QUOTE_NONE)
            self.lexicon = {key: segmental for key, segmental, _frequency in rows}
        self.chain = BigramChain(plugin)
        self.chain.load(open(lexicon_path, encoding="utf-8"))  # closed by wuggy

    def generate_candidates(self, key: str) -> list[str]:
        """Syllabified non-words for a lexicon key, sorted; the same ones for a given seed.

        Once `num_candidates` are found, each wider pass still adds one: 20 gives about 30.
        """
        random.seed(f"{self.seed} {key}")  # wuggy shuffles with the global generator
        reference = self.plugin.transform(self.lexicon[key]).representation
        chain = self.chain
        # wuggy also starts from longer words: without `sequence_length`, it returns their beginnings
        for attribute in ("sequence_length", "segment_length"):
            chain = chain.attribute_filter(reference, attribute)

        fakes: dict[str, str] = {}  # surface form -> syllabified
        # as many passes as the original (`num_candidates` - 1), or more while too few are found:
        # 2**19 is above any transition count, so the last pass sees every possible non-word
        for exponent in range(1, max(self.num_candidates, 20)):
            if exponent >= self.num_candidates and len(fakes) >= self.num_candidates:
                break
            deviation = 2**exponent
            subchain = chain.frequency_filter(reference, deviation, deviation)
            for sequence in subchain.generate():
                plain = self.plugin.output_plain(sequence)
                if plain in self.lexicon or plain in fakes:
                    continue
                fakes[plain] = self.plugin.output_syllabic(sequence)
                if len(fakes) >= self.num_candidates:
                    break
        return sorted(fakes.values())
