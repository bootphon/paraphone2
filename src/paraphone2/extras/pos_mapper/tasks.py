import collections.abc
import json
from pathlib import Path

import spacy

from paraphone2.core import BaseTask, Workspace, logger
from paraphone2.pipeline.imports.language import installed_pack
from paraphone2.pipeline.imports.tasks import DatasetIndexCSV
from paraphone2.pipeline.tokenize.tasks import iter_jsonl_texts


class PosMapTask(BaseTask):
    """Tag the corpus with spaCy and write generated/word2pos.json (word -> majority UPOS)."""

    requires = ["config.yml"]
    creates = ["generated/word2pos.json"]
    stats_subpath = Path("pos_map.yaml")

    def _resolve_model(self, workspace: Workspace) -> tuple[str, str]:
        """(model id, source) from the pack's `pos_model`."""
        pack = installed_pack(workspace)
        if pack.pos_model is None:
            raise ValueError(
                f"no POS model for lang {workspace.lang!r}: set `pos_model` in the language pack"
            )
        if pack.pos_model_source == "huggingface":
            # TODO fix resolve model path
            model_path = "..."
            return model_path, "huggingface"
        return pack.pos_model, pack.pos_model_source

    def _load_model(self, workspace: Workspace) -> "spacy.language.Language":
        model, source = self._resolve_model(workspace)
        try:
            return spacy.load(model, disable=["parser", "ner", "lemmatizer"])
        except OSError as err:
            command = (
                f'hf download "{model}"'
                if source == "huggingface"
                else f"python -m spacy download {model}"
            )
            raise RuntimeError(
                f"POS model {model!r} not installed; download it with: {command}"
            ) from err

    def _corpus_lines(self, workspace: Workspace) -> "collections.abc.Iterator[str]":
        """Non-empty lines of every text dataset: `corpus` files and `jsonl` records.

        Raises:
            FileNotFoundError: if no dataset carries text (only `words` datasets).
        """
        datasets = workspace.config.get("datasets", {})
        texts = {
            name: e
            for name, e in datasets.items()
            if e.get("type") in ("corpus", "jsonl")
        }
        if not texts:
            raise FileNotFoundError(
                "pos-map needs a corpus or jsonl (text) dataset; words datasets carry no text"
            )
        for name, entry in texts.items():
            if entry["type"] == "jsonl":
                for _record_id, text in iter_jsonl_texts(workspace, name, entry):
                    for line in text.splitlines():
                        if line.strip():
                            yield line
                continue
            index = DatasetIndexCSV(workspace.imported_datasets / name / "index.csv")
            for _file_id, rel_path in index:
                text_path = workspace.root_path / rel_path
                try:
                    with text_path.open(encoding="utf-8", errors="replace") as handle:
                        for line in handle:
                            if line.strip():
                                yield line
                except FileNotFoundError:
                    logger.warning(f"pos-map: missing text {text_path}")

    def run(self, workspace: Workspace) -> None:
        nlp = self._load_model(workspace)
        counts: dict[str, collections.Counter[str]] = collections.defaultdict(
            collections.Counter
        )
        for doc in nlp.pipe(self._corpus_lines(workspace), batch_size=256):
            for token in doc:
                if token.is_alpha:
                    counts[token.text.lower()][token.pos_] += 1

        word2pos = {word: tags.most_common(1)[0][0] for word, tags in counts.items()}
        workspace.word2pos.parent.mkdir(parents=True, exist_ok=True)
        workspace.word2pos.write_text(json.dumps(word2pos))
        self.stats = {"words": len(word2pos)}
        logger.info(f"Wrote {len(word2pos)} word->POS entries to {workspace.word2pos}")
