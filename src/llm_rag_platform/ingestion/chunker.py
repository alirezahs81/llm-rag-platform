"""
Document chunking strategies.
"""
import re
from typing import List, Optional
from dataclasses import dataclass
import tiktoken

from llm_rag_platform.ingestion.base import BaseChunker, Document
from llm_rag_platform.config import load_ingestion_config


class RecursiveChunker(BaseChunker):
    """Recursive character-based chunking with configurable separators."""
    
    def __init__(self, config=None):
        super().__init__(config)
        chunking_config = config.get("chunking", {}).get("recursive", {}) if config else {}
        self.chunk_size = chunking_config.get("chunk_size", 1000)
        self.chunk_overlap = chunking_config.get("chunk_overlap", 200)
        self.separators = chunking_config.get("separators", ["\n\n", "\n", ". ", " ", ""])
        self.keep_separator = chunking_config.get("keep_separator", True)
        self.encoding = tiktoken.get_encoding("cl100k_base")
    
    def _count_tokens(self, text: str) -> int:
        return len(self.encoding.encode(text))
    
    def chunk(self, document: Document) -> List[Document]:
        """Split document recursively by separators."""
        if self._count_tokens(document.content) <= self.chunk_size:
            return [document]
        
        chunks = self._split_text(document.content)
        return [self._create_chunk(document, chunk, i, 0, 0) for i, chunk in enumerate(chunks)]
    
    def _split_text(self, text: str) -> List[str]:
        """Recursively split text by separators."""
        # Try each separator in order
        for separator in self.separators:
            if separator == "":
                # Character-level split
                return self._split_by_chars(text)
            
            splits = text.split(separator)
            if len(splits) > 1:
                # Rejoin with separator if keep_separator
                if self.keep_separator and separator:
                    splits = [s + separator for s in splits[:-1]] + [splits[-1]]
                
                # Check if any split is too large
                good_splits = []
                for split in splits:
                    if self._count_tokens(split) <= self.chunk_size:
                        good_splits.append(split)
                    else:
                        # Recursively split
                        good_splits.extend(self._split_text(split))
                
                # Merge small chunks with overlap
                return self._merge_chunks(good_splits)
        
        # Fallback to character split
        return self._split_by_chars(text)
    
    def _split_by_chars(self, text: str) -> List[str]:
        """Split by characters with token limit."""
        tokens = self.encoding.encode(text)
        chunks = []
        
        for i in range(0, len(tokens), self.chunk_size - self.chunk_overlap):
            chunk_tokens = tokens[i:i + self.chunk_size]
            chunks.append(self.encoding.decode(chunk_tokens))
        
        return chunks
    
    def _merge_chunks(self, chunks: List[str]) -> List[str]:
        """Merge small chunks and add overlap."""
        if not chunks:
            return []
        
        merged = []
        current = chunks[0]
        
        for chunk in chunks[1:]:
            if self._count_tokens(current) + self._count_tokens(chunk) <= self.chunk_size:
                current += chunk
            else:
                merged.append(current)
                # Add overlap from end of current
                overlap_tokens = self.encoding.encode(current)[-self.chunk_overlap:]
                overlap_text = self.encoding.decode(overlap_tokens)
                current = overlap_text + chunk
        
        merged.append(current)
        return merged


class SemanticChunker(BaseChunker):
    """Semantic chunking using embeddings to find semantic boundaries."""
    
    def __init__(self, config=None):
        super().__init__(config)
        chunking_config = config.get("chunking", {}).get("semantic", {}) if config else {}
        self.chunk_size = chunking_config.get("chunk_size", 1000)
        self.min_chunk_size = chunking_config.get("min_chunk_size", 100)
        self.max_chunk_size = chunking_config.get("max_chunk_size", 2000)
        self.breakpoint_threshold_type = chunking_config.get("breakpoint_threshold_type", "percentile")
        self.breakpoint_threshold_amount = chunking_config.get("breakpoint_threshold_amount", 95)
        self.embedding_model_name = chunking_config.get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2")
        self._embedding_model = None
        self.encoding = tiktoken.get_encoding("cl100k_base")
    
    def _get_embedding_model(self):
        """Lazy load embedding model."""
        if self._embedding_model is None:
            from sentence_transformers import SentenceTransformer
            self._embedding_model = SentenceTransformer(self.embedding_model_name)
        return self._embedding_model
    
    def chunk(self, document: Document) -> List[Document]:
        """Split document using semantic similarity."""
        sentences = self._split_sentences(document.content)
        
        if len(sentences) <= 1:
            return [document]
        
        # Get embeddings
        model = self._get_embedding_model()
        embeddings = model.encode(sentences)
        
        # Calculate similarities
        similarities = self._calculate_similarities(embeddings)
        
        # Find breakpoints
        breakpoints = self._find_breakpoints(similarities)
        
        # Create chunks
        chunks = self._create_chunks_from_breakpoints(sentences, breakpoints)
        
        return [self._create_chunk(document, chunk, i, 0, 0) for i, chunk in enumerate(chunks)]
    
    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentences."""
        # Simple sentence splitting - could use nltk or spacy for better results
        import re
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip()]
    
    def _calculate_similarities(self, embeddings) -> List[float]:
        """Calculate cosine similarity between adjacent embeddings."""
        import numpy as np
        similarities = []
        for i in range(len(embeddings) - 1):
            sim = np.dot(embeddings[i], embeddings[i + 1]) / (
                np.linalg.norm(embeddings[i]) * np.linalg.norm(embeddings[i + 1])
            )
            similarities.append(float(sim))
        return similarities
    
    def _find_breakpoints(self, similarities: List[float]) -> List[int]:
        """Find chunk breakpoints based on similarity drops."""
        import numpy as np
        
        if self.breakpoint_threshold_type == "percentile":
            threshold = np.percentile(similarities, self.breakpoint_threshold_amount)
        elif self.breakpoint_threshold_type == "standard_deviation":
            threshold = np.mean(similarities) - self.breakpoint_threshold_amount * np.std(similarities)
        elif self.breakpoint_threshold_type == "interquartile":
            q1 = np.percentile(similarities, 25)
            q3 = np.percentile(similarities, 75)
            iqr = q3 - q1
            threshold = q1 - self.breakpoint_threshold_amount * iqr
        else:
            threshold = self.breakpoint_threshold_amount
        
        breakpoints = [i for i, sim in enumerate(similarities) if sim < threshold]
        return breakpoints
    
    def _create_chunks_from_breakpoints(self, sentences: List[str], breakpoints: List[int]) -> List[str]:
        """Create text chunks from breakpoints."""
        chunks = []
        start = 0
        
        for bp in breakpoints:
            chunk = " ".join(sentences[start:bp + 1])
            if len(chunk) >= self.min_chunk_size:
                chunks.append(chunk)
            start = bp + 1
        
        # Last chunk
        if start < len(sentences):
            chunk = " ".join(sentences[start:])
            if len(chunk) >= self.min_chunk_size:
                chunks.append(chunk)
        
        # Merge small chunks
        return self._enforce_size_limits(chunks)
    
    def _enforce_size_limits(self, chunks: List[str]) -> List[str]:
        """Ensure chunks are within size limits."""
        result = []
        current = ""
        
        for chunk in chunks:
            if len(current) + len(chunk) <= self.max_chunk_size:
                current += " " + chunk if current else chunk
            else:
                if current:
                    result.append(current)
                current = chunk
        
        if current:
            result.append(current)
        
        # Split oversized chunks
        final = []
        for chunk in result:
            if len(chunk) > self.max_chunk_size:
                # Split by sentences
                sentences = self._split_sentences(chunk)
                temp = ""
                for sent in sentences:
                    if len(temp) + len(sent) <= self.max_chunk_size:
                        temp += " " + sent if temp else sent
                    else:
                        if temp:
                            final.append(temp)
                        temp = sent
                if temp:
                    final.append(temp)
            else:
                final.append(chunk)
        
        return final


class MarkdownChunker(BaseChunker):
    """Markdown-aware chunking that respects document structure."""
    
    def __init__(self, config=None):
        super().__init__(config)
        chunking_config = config.get("chunking", {}).get("markdown", {}) if config else {}
        self.chunk_size = chunking_config.get("chunk_size", 1500)
        self.chunk_overlap = chunking_config.get("chunk_overlap", 150)
        self.headers_to_split_on = chunking_config.get("headers_to_split_on", [
            ("#", "header_1"),
            ("##", "header_2"),
            ("###", "header_3"),
        ])
        self.encoding = tiktoken.get_encoding("cl100k_base")
    
    def chunk(self, document: Document) -> List[Document]:
        """Split markdown by headers."""
        from langchain_text_splitters import MarkdownHeaderTextSplitter
        
        splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=self.headers_to_split_on,
            strip_headers=False,
        )
        
        # Split by headers
        header_splits = splitter.split_text(document.content)
        
        # Further split large sections
        chunks = []
        for split in header_splits:
            if self._count_tokens(split.page_content) <= self.chunk_size:
                chunks.append(split.page_content)
            else:
                # Further split with recursive chunker
                recursive = RecursiveChunker(self.config)
                temp_doc = Document(
                    id="temp",
                    content=split.page_content,
                    metadata=split.metadata,
                )
                sub_chunks = recursive.chunk(temp_doc)
                chunks.extend([c.content for c in sub_chunks])
        
        return [self._create_chunk(document, chunk, i, 0, 0) for i, chunk in enumerate(chunks)]
    
    def _count_tokens(self, text: str) -> int:
        return len(self.encoding.encode(text))


class CodeChunker(BaseChunker):
    """Code-aware chunking for source files."""
    
    def __init__(self, config=None):
        super().__init__(config)
        chunking_config = config.get("chunking", {}).get("code", {}) if config else {}
        self.chunk_size = chunking_config.get("chunk_size", 1500)
        self.chunk_overlap = chunking_config.get("chunk_overlap", 150)
        self.language = chunking_config.get("language", "python")
        self.encoding = tiktoken.get_encoding("cl100k_base")
    
    def chunk(self, document: Document) -> List[Document]:
        """Split code by functions/classes."""
        # Try to use tree-sitter for proper AST parsing
        try:
            return self._chunk_with_treesitter(document)
        except Exception:
            # Fallback to recursive
            recursive = RecursiveChunker(self.config)
            return recursive.chunk(document)
    
    def _chunk_with_treesitter(self, document: Document) -> List[Document]:
        """Use tree-sitter for code-aware chunking."""
        try:
            import tree_sitter_languages
            from tree_sitter import Parser
            
            language = tree_sitter_languages.get_language(self.language)
            parser = Parser()
            parser.set_language(language)
            
            tree = parser.parse(document.content.encode())
            
            chunks = []
            
            def extract_nodes(node, parent_content=""):
                if node.type in ["function_definition", "class_definition", "method_definition"]:
                    content = document.content[node.start_byte:node.end_byte]
                    if len(content) <= self.chunk_size:
                        chunks.append(content)
                    else:
                        # Split large functions
                        for i in range(0, len(content), self.chunk_size - self.chunk_overlap):
                            chunks.append(content[i:i + self.chunk_size])
                
                for child in node.children:
                    extract_nodes(child, parent_content)
            
            chunks = []
            extract_nodes(tree.root_node)
            
            return [self._create_chunk(document, chunk, i, 0, 0) for i, chunk in enumerate(chunks)]
            
        except ImportError:
            # Fallback
            recursive = RecursiveChunker(self.config)
            return recursive.chunk(document)