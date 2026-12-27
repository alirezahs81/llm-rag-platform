"""
Metadata enrichment for documents.
"""

import re
from typing import Any

from llm_rag_platform.ingestion.base import BaseMetadataEnricher, Document


class EntityEnricher(BaseMetadataEnricher):
    """Extract named entities from document content."""

    def __init__(self, config=None):
        super().__init__(config)
        metadata_config = config.get("metadata", {}) if config else {}
        self.extract_entities = metadata_config.get("extract_entities", True)
        self.entity_types = metadata_config.get(
            "entity_types",
            ["PERSON", "ORG", "DATE", "LOC", "MONEY", "PERCENT", "NRP", "IR_NATIONAL_ID"],
        )
        self.languages = metadata_config.get("languages", ["en", "fa"])
        self._nlp = None
        self._persian_nlp = None

    def can_enrich(self, document: Document) -> bool:
        return self.extract_entities and len(document.content) > 50

    async def enrich(self, document: Document) -> Document:
        entities = self._extract_entities(document.content)
        if entities:
            document.metadata["entities"] = entities
            document.metadata["entity_counts"] = self._count_entities(entities)
        return document

    def _get_nlp(self):
        if self._nlp is None:
            try:
                import spacy

                self._nlp = spacy.load("en_core_web_sm")
            except (ImportError, OSError):
                self._nlp = None
        return self._nlp

    def _get_persian_nlp(self):
        if self._persian_nlp is None:
            try:
                import hazm

                self._persian_nlp = hazm
            except ImportError:
                self._persian_nlp = None
        return self._persian_nlp

    def _extract_entities(self, text: str) -> list[dict[str, Any]]:
        entities: list[dict[str, Any]] = []
        nlp = self._get_nlp()
        if nlp:
            doc = nlp(text[:100000])
            for ent in doc.ents:
                if ent.label_ in self.entity_types:
                    entities.append(
                        {
                            "text": ent.text,
                            "label": ent.label_,
                            "start": ent.start_char,
                            "end": ent.end_char,
                            "confidence": 1.0,
                        }
                    )
        entities.extend(self._extract_regex_entities(text))
        return entities

    def _extract_regex_entities(self, text: str) -> list[dict[str, Any]]:
        entities: list[dict[str, Any]] = []
        patterns = {
            "EMAIL": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
            "PHONE": r"(\+98|0)?9\d{9}\b",
            "IR_NATIONAL_ID": r"\b\d{10}\b",
            "URL": r"https?://[^\s]+",
            "IP_ADDRESS": r"\b(?:\d{1,3}\.){3}\d{1,3}\b",
            "CREDIT_CARD": r"\b(?:\d{4}[-\s]?){3}\d{4}\b",
            "DATE": r"\b\d{4}[-/]\d{2}[-/]\d{2}\b",
            "TIME": r"\b\d{2}:\d{2}(?::\d{2})?\b",
        }
        always = {"EMAIL", "PHONE", "URL", "IP_ADDRESS", "CREDIT_CARD", "DATE", "TIME"}
        for label, pattern in patterns.items():
            if label in self.entity_types or label in always:
                for match in re.finditer(pattern, text):
                    entities.append(
                        {
                            "text": match.group(),
                            "label": label,
                            "start": match.start(),
                            "end": match.end(),
                            "confidence": 0.9,
                        }
                    )
        return entities

    def _count_entities(self, entities: list[dict[str, Any]]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for ent in entities:
            label = ent["label"]
            counts[label] = counts.get(label, 0) + 1
        return counts


class KeywordEnricher(BaseMetadataEnricher):
    """Extract keywords from document content."""

    def __init__(self, config=None):
        super().__init__(config)
        metadata_config = config.get("metadata", {}) if config else {}
        self.extract_keywords = metadata_config.get("extract_keywords", True)
        self.max_keywords = metadata_config.get("max_keywords", 10)
        self.language = metadata_config.get("language", "en")

    def can_enrich(self, document: Document) -> bool:
        return self.extract_keywords and len(document.content) > 100

    async def enrich(self, document: Document) -> Document:
        # Lightweight placeholder when KeyBERT/sklearn are unavailable
        words = [w.strip(".,!?;:").lower() for w in document.content.split() if len(w) > 3]
        uniq = list(dict.fromkeys(words))[: self.max_keywords]
        if uniq:
            document.metadata["keywords"] = [{"keyword": w, "score": 1.0} for w in uniq]
        return document


class SummaryEnricher(BaseMetadataEnricher):
    def __init__(self, config=None):
        super().__init__(config)
        self.enabled = config.get("generate_summary", False) if config else False
        self.max_length = config.get("summary_max_length", 200) if config else 200

    def can_enrich(self, document: Document) -> bool:
        return self.enabled and len(document.content) > 500

    async def enrich(self, document: Document) -> Document:
        document.metadata["summary"] = document.content[: self.max_length] + "..."
        return document


class ClassificationEnricher(BaseMetadataEnricher):
    def __init__(self, config=None):
        super().__init__(config)
        self.enabled = config.get("classify_document", False) if config else False

    def can_enrich(self, document: Document) -> bool:
        return self.enabled and len(document.content) > 200

    async def enrich(self, document: Document) -> Document:
        return document


class LanguageEnricher(BaseMetadataEnricher):
    def __init__(self, config=None):
        super().__init__(config)
        self.enabled = config.get("detect_language", True) if config else True
        self.supported_languages = (
            config.get("supported_languages", ["en", "fa", "ar", "tr", "ur"]) if config else []
        )

    def can_enrich(self, document: Document) -> bool:  # noqa: ARG002
        return self.enabled

    async def enrich(self, document: Document) -> Document:
        document.metadata["language"] = {"code": "unknown", "confidence": 0.0}
        document.metadata["language_supported"] = False
        return document
