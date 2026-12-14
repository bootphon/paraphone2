import collections.abc
import json
from pathlib import Path

import spacy

from paraphone2.core import BaseTask, Workspace, logger
from paraphone2.pipeline.imports.language import installed_pack
from paraphone2.pipeline.imports.tasks import DatasetIndexCSV

_SPACY_MODELS: dict[str, str] = {"en": "en_core_web_sm", "fr": "fr_core_news_sm"}


class PosMapTask(BaseTask):
    """Tag the corpus with spaCy and write generated/word2pos.json (word -> majority UPOS)."""

    requires = ["config.yml"]
    creates = ["generated/word2pos.json"]
    stats_subpath = Path("pos_map.yaml")

    def _resolve_model(self, workspace: Workspace) -> tuple[str, str]:
        """(model id, source) from the pack's `pos_model`, else the built-in spaCy default."""
        pack = installed_pack(workspace)
        if pack.pos_model_source == "huggingface" and pack.pos_model is not None:
            # TODO fix resolve model path
            model_path = "..."
            return model_path, "huggingface"
        if pack.pos_model_source == "spacy" and pack.pos_model is not None:
            return pack.pos_model, pack.pos_model_source

        # No model in language pack, use default for language
        model = _SPACY_MODELS.get(workspace.lang)
        if model is None:
            raise ValueError(
                f"no POS model for lang {workspace.lang!r}: set `pos_model` in the language pack"
            )
        return model, "spacy"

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
        datasets = workspace.config.get("datasets", {})
        corpora = [name for name, e in datasets.items() if e.get("type") == "corpus"]
        if not corpora:
            raise FileNotFoundError(
                "pos-map needs a corpus (raw text) dataset; words datasets carry no text"
            )
        for name in corpora:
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
