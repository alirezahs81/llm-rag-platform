"""
Metadata enrichment for documents.
"""
import re
from typing import List, Optional
from datetime import datetime
from dataclasses import dataclass

from llm_rag_platform.ingestion.base import BaseMetadataEnricher, Document
from llm_rag_platform.config import load_ingestion_config


class EntityEnricher(BaseMetadataEnricher):
    """Extract named entities from document content."""
    
    def __init__(self, config=None):
        super().__init__(config)
        metadata_config = config.get("metadata", {}) if config else {}
        self.extract_entities = metadata_config.get("extract_entities", True)
        self.entity_types = metadata_config.get("entity_types", [
            "PERSON", "ORG", "DATE", "LOC", "MONEY", "PERCENT", "NRP", "IR_NATIONAL_ID"
        ])
        self.languages = metadata_config.get("languages", ["en", "fa"])
        self._nlp = None
        self._persian_nlp = None
    
    def can_enrich(self, document: Document) -> bool:
        return self.extract_entities and len(document.content) > 50
    
    async def enrich(self, document: Document) -> Document:
        """Extract entities from document."""
        entities = self._extract_entities(document.content)
        
        if entities:
            document.metadata["entities"] = entities
            document.metadata["entity_counts"] = self._count_entities(entities)
        
        return document
    
    def _get_nlp(self):
        """Lazy load spaCy model."""
        if self._nlp is None:
            try:
                import spacy
                self._nlp = spacy.load("en_core_web_sm")
            except (ImportError, OSError):
                # Optional NLP package or model is not installed
                self._nlp = None
        return self._nlp
    
    def _get_persian_nlp(self):
        """Lazy load Persian NLP."""
        if self._persian_nlp is None:
            try:
                import hazm
                self._persian_nlp = hazm
            except ImportError:
                self._persian_nlp = None
        return self._persian_nlp
    
    def _extract_entities(self, text: str) -> List[dict]:
        """Extract entities from text."""
        entities = []
        
        # English entities
        nlp = self._get_nlp()
        if nlp:
            doc = nlp(text[:100000])  # Limit for performance
            for ent in doc.ents:
                if ent.label_ in self.entity_types:
                    entities.append({
                        "text": ent.text,
                        "label": ent.label_,
                        "start": ent.start_char,
                        "end": ent.end_char,
                        "confidence": 1.0,  # spaCy doesn't provide confidence
                    })
        
        # Persian entities (using regex patterns)
        persian_entities = self._extract_persian_entities(text)
        entities.extend(persian_entities)
        
        # Regex-based entities for common patterns
        regex_entities = self._extract_regex_entities(text)
        entities.extend(regex_entities)
        
        return entities
    
    def _extract_persian_entities(self, text: str) -> List[dict]:
        """Extract Persian entities using hazm."""
        entities = []
        try:
            hazm = self._get_persian_nlp()
            if hazm:
                normalizer = hazm.Normalizer()
                tokenizer = hazm.WordTokenizer()
                tagger = hazm.POSTagger(model='resources/postagger.model')
                chunker = hazm.ChunkingTagger()
                
                normalized = normalizer.normalize(text)
                tokens = tokenizer.tokenize(normalized)
                tagged = tagger.tag(tokens)
                chunks = chunker.chunk(tagged)
                
                # Extract named entities from chunks
                for chunk in chunks:
                    if chunk[1] in ['NP', 'VP']:  # Noun phrase, Verb phrase
                        entity_text = " ".join([t[0] for t in chunk[0]])
                        if len(entity_text) > 2:
                            entities.append({
                                "text": entity_text,
                                "label": "PERSIAN_ENTITY",
                                "start": text.find(entity_text),
                                "end": text.find(entity_text) + len(entity_text),
                                "confidence": 0.7,
                            })
        except Exception:
            pass
        
        return entities
    
    def _extract_regex_entities(self, text: str) -> List[dict]:
        """Extract entities using regex patterns."""
        entities = []
        
        patterns = {
            "EMAIL": r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
            "PHONE": r'(\+98|0)?9\d{9}\b',
            "IR_NATIONAL_ID": r'\b\d{10}\b',
            "URL": r'https?://[^\s]+',
            "IP_ADDRESS": r'\b(?:\d{1,3}\.){3}\d{1,3}\b',
            "CREDIT_CARD": r'\b(?:\d{4}[-\s]?){3}\d{4}\b',
            "DATE": r'\b\d{4}[-/]\d{2}[-/]\d{2}\b',
            "TIME": r'\b\d{2}:\d{2}(?::\d{2})?\b',
        }
        
        for label, pattern in patterns.items():
            if label in self.entity_types or label in ["EMAIL", "PHONE", "URL", "IP_ADDRESS", "CREDIT_CARD", "DATE", "TIME"]:
                for match in re.finditer(pattern, text):
                    entities.append({
                        "text": match.group(),
                        "label": label,
                        "start": match.start(),
                        "end": match.end(),
                        "confidence": 0.9,
                    })
        
        return entities
    
    def _count_entities(self, entities: List[dict]) -> dict:
        """Count entities by type."""
        counts = {}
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
        self._kw_model = None
    
    def can_enrich(self, document: Document) -> bool:
        return self.extract_keywords and len(document.content) > 100
    
    async def enrich(self, document: Document) -> Document:
        """Extract keywords from document."""
        keywords = self._extract_keywords(document.content)
        
        if keywords:
            document.metadata["keywords"] = keywords
        
        return document
    
    def _get_kw_model(self):
        """Lazy load KeyBERT model."""
        if self._kw_model is None:
            try:
                from keybert import KeyBERT
                self._kw_model = KeyBERT()
            except ImportError:
                self._kw_model = None
        return self._kw_model
    
    def _extract_keywords(self, text: str) -> List[dict]:
        """Extract keywords using KeyBERT or fallback."""
        # Try KeyBERT
        model = self._get_kw_model()
        if model:
            try:
                keywords = model.extract_keywords(
                    text,
                    keyphrase_ngram_range=(1, 2),
                    stop_words=self.language if self.language != "fa" else "english",
                    top_n=self.max_keywords,
                    use_mmr=True,
                    diversity=0.5,
                )
                return [
                    {"keyword": kw, "score": float(score)}
                    for kw, score in keywords
                ]
            except Exception:
                pass
        
        # Fallback: TF-IDF based
        return self._extract_tfidf_keywords(text)
    
    def _extract_tfidf_keywords(self, text: str) -> List[dict]:
        """Extract keywords using TF-IDF."""
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            import numpy as np
            
            vectorizer = TfidfVectorizer(
                max_features=self.max_keywords * 2,
                stop_words=self.language if self.language != "fa" else "english",
                ngram_range=(1, 2),
                min_df=1,
                max_df=0.95,
            )
            
            tfidf = vectorizer.fit_transform([text])
            feature_names = vectorizer.get_feature_names_out()
            scores = tfidf.toarray()[0]
            
            # Get top keywords
            top_indices = scores.argsort()[-self.max_keywords:][::-1]
            
            return [
                {"keyword": feature_names[i], "score": float(scores[i])}
                for i in top_indices if scores[i] > 0
            ]
        except Exception:
            return []


class SummaryEnricher(BaseMetadataEnricher):
    """Generate summary for document."""
    
    def __init__(self, config=None):
        super().__init__(config)
        self.enabled = config.get("generate_summary", False) if config else False
        self.max_length = config.get("summary_max_length", 200) if config else 200
    
    def can_enrich(self, document: Document) -> bool:
        return self.enabled and len(document.content) > 500
    
    async def enrich(self, document: Document) -> Document:
        """Generate summary."""
        summary = self._generate_summary(document.content)
        
        if summary:
            document.metadata["summary"] = summary
        
        return document
    
    def _generate_summary(self, text: str) -> str:
        """Generate extractive summary."""
        try:
            from sumy.parsers.plaintext import PlaintextParser
            from sumy.nlp.tokenizers import Tokenizer
            from sumy.summarizers.lsa import LsaSummarizer
            from sumy.nlp.stemmers import Stemmer
            from sumy.utils import get_stop_words
            
            parser = PlaintextParser.from_string(text, Tokenizer("english"))
            stemmer = Stemmer("english")
            summarizer = LsaSummarizer(stemmer)
            summarizer.stop_words = get_stop_words("english")
            
            sentences = summarizer(parser.document, 3)
            summary = " ".join(str(s) for s in sentences)
            
            return summary[:self.max_length]
        except Exception:
            # Fallback: first N characters
            return text[:self.max_length] + "..."


class ClassificationEnricher(BaseMetadataEnricher):
    """Classify document into categories."""
    
    def __init__(self, config=None):
        super().__init__(config)
        self.enabled = config.get("classify_document", False) if config else False
        self.categories = config.get("categories", [
            "technical", "business", "legal", "medical", "financial",
            "educational", "news", "blog", "documentation", "code"
        ]) if config else []
    
    def can_enrich(self, document: Document) -> bool:
        return self.enabled and len(document.content) > 200
    
    async def enrich(self, document: Document) -> Document:
        """Classify document."""
        categories = self._classify(document.content)
        
        if categories:
            document.metadata["categories"] = categories
        
        return document
    
    def _classify(self, text: str) -> List[dict]:
        """Classify document using zero-shot classification."""
        try:
            from transformers import pipeline
            
            classifier = pipeline(
                "zero-shot-classification",
                model="facebook/bart-large-mnli",
            )
            
            result = classifier(text[:1000], self.categories, multi_label=True)
            
            return [
                {"label": label, "score": float(score)}
                for label, score in zip(result["labels"], result["scores"])
                if score > 0.3
            ]
        except Exception:
            return []


class LanguageEnricher(BaseMetadataEnricher):
    """Detect document language."""
    
    def __init__(self, config=None):
        super().__init__(config)
        self.enabled = config.get("detect_language", True) if config else True
        self.supported_languages = config.get("supported_languages", ["en", "fa", "ar", "tr", "ur"]) if config else []
    
    def can_enrich(self, document: Document) -> bool:
        return self.enabled
    
    async def enrich(self, document: Document) -> Document:
        """Detect language."""
        lang = self._detect_language(document.content)
        
        if lang:
            document.metadata["language"] = lang
            document.metadata["language_supported"] = lang in self.supported_languages
        
        return document
    
    def _detect_language(self, text: str) -> str:
        """Detect text language."""
        try:
            from langdetect import detect, detect_langs
            
            # Use first 1000 chars for speed
            sample = text[:1000]
            lang = detect(sample)
            
            # Get confidence
            langs = detect_langs(sample)
            confidence = langs[0].prob if langs else 0
            
            return {
                "code": lang,
                "confidence": float(confidence),
            }
        except Exception:
            return {"code": "unknown", "confidence": 0.0}