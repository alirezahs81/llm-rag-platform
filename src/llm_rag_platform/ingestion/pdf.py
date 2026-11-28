"""
PDF document loader.
"""
import fitz  # PyMuPDF
from typing import AsyncIterator
from pathlib import Path

from llm_rag_platform.ingestion.base import BaseLoader, Document


class PDFLoader(BaseLoader):
    """Loader for PDF documents using PyMuPDF."""
    
    def __init__(self, config=None):
        super().__init__(config)
        self.supported_extensions = [".pdf"]
    
    def can_load(self, source: str) -> bool:
        path = Path(source)
        return path.suffix.lower() == ".pdf"
    
    async def load(self, source: str) -> AsyncIterator[Document]:
        """Load PDF and yield documents per page."""
        path = Path(source)
        
        doc = fitz.open(str(path))
        
        try:
            for page_num in range(len(doc)):
                page = doc[page_num]
                text = page.get_text()
                
                if not text.strip():
                    continue
                
                metadata = self.get_metadata(source, text)
                metadata.update({
                    "page_number": page_num + 1,
                    "total_pages": len(doc),
                })
                
                # Extract images info if needed
                images = page.get_images(full=True)
                if images:
                    metadata["has_images"] = True
                    metadata["image_count"] = len(images)
                
                yield Document(
                    id=f"{metadata['content_hash']}_p{page_num + 1}",
                    content=text,
                    metadata=metadata,
                )
        finally:
            doc.close()


class PDFLoaderAdvanced(BaseLoader):
    """Advanced PDF loader with layout analysis."""
    
    def __init__(self, config=None):
        super().__init__(config)
        self.supported_extensions = [".pdf"]
        self.extract_tables = config.get("extract_tables", False) if config else False
        self.extract_images = config.get("extract_images", False) if config else False
    
    def can_load(self, source: str) -> bool:
        path = Path(source)
        return path.suffix.lower() == ".pdf"
    
    async def load(self, source: str) -> AsyncIterator[Document]:
        """Load PDF with advanced extraction."""
        path = Path(source)
        
        doc = fitz.open(str(path))
        
        try:
            for page_num in range(len(doc)):
                page = doc[page_num]
                
                # Get text with layout preservation
                text = page.get_text("text")
                
                if not text.strip():
                    continue
                
                metadata = self.get_metadata(source, text)
                metadata.update({
                    "page_number": page_num + 1,
                    "total_pages": len(doc),
                })
                
                # Extract structured content
                blocks = page.get_text("dict")["blocks"]
                structured_content = self._process_blocks(blocks)
                metadata["structured_blocks"] = len(structured_content)
                
                # Tables
                if self.extract_tables:
                    tables = self._extract_tables(page)
                    if tables:
                        metadata["tables"] = tables
                
                yield Document(
                    id=f"{metadata['content_hash']}_p{page_num + 1}",
                    content=text,
                    metadata=metadata,
                )
        finally:
            doc.close()
    
    def _process_blocks(self, blocks):
        """Process text blocks for structure."""
        processed = []
        for block in blocks:
            if block["type"] == 0:  # Text block
                for line in block["lines"]:
                    line_text = " ".join(span["text"] for span in line["spans"])
                    if line_text.strip():
                        processed.append({
                            "text": line_text,
                            "bbox": line["bbox"],
                            "font": line["spans"][0]["font"] if line["spans"] else None,
                            "size": line["spans"][0]["size"] if line["spans"] else None,
                        })
        return processed
    
    def _extract_tables(self, page):
        """Extract tables from page."""
        # Would use pdfplumber or similar for table extraction
        return []


class PDFLoaderUnstructured(BaseLoader):
    """PDF loader using Unstructured library for best results."""
    
    def __init__(self, config=None):
        super().__init__(config)
        self.supported_extensions = [".pdf"]
        self.strategy = config.get("strategy", "hi_res") if config else "hi_res"
        self.languages = config.get("languages", ["en"]) if config else ["en"]
    
    def can_load(self, source: str) -> bool:
        path = Path(source)
        return path.suffix.lower() == ".pdf"
    
    async def load(self, source: str) -> AsyncIterator[Document]:
        """Load using Unstructured."""
        try:
            from unstructured.partition.pdf import partition_pdf
            
            elements = partition_pdf(
                filename=source,
                strategy=self.strategy,
                languages=self.languages,
                infer_table_structure=True,
                include_page_breaks=True,
            )
            
            current_page = 1
            page_content = []
            
            for element in elements:
                if hasattr(element, "metadata") and element.metadata.page_number:
                    page_num = element.metadata.page_number
                    
                    if page_num != current_page:
                        # Yield previous page
                        if page_content:
                            text = "\n".join(page_content)
                            yield self._create_document(source, text, current_page)
                            page_content = []
                        current_page = page_num
                
                if element.text.strip():
                    page_content.append(element.text)
            
            # Yield last page
            if page_content:
                text = "\n".join(page_content)
                yield self._create_document(source, text, current_page)
                
        except ImportError:
            # Fallback to PyMuPDF
            fallback = PDFLoader(self.config)
            async for doc in fallback.load(source):
                yield doc
    
    def _create_document(self, source: str, text: str, page_num: int) -> Document:
        metadata = self.get_metadata(source, text)
        metadata.update({
            "page_number": page_num,
        })
        return Document(
            id=f"{metadata['content_hash']}_p{page_num}",
            content=text,
            metadata=metadata,
        )