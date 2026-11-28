"""
Markdown document loader.
"""
import markdown
import frontmatter
from pathlib import Path
from typing import AsyncIterator
from bs4 import BeautifulSoup

from llm_rag_platform.ingestion.base import BaseLoader, Document


class MarkdownLoader(BaseLoader):
    """Loader for Markdown documents with frontmatter support."""
    
    def __init__(self, config=None):
        super().__init__(config)
        self.supported_extensions = [".md", ".markdown", ".mdown", ".mkd", ".txt", ".text"]
        self.parse_frontmatter = config.get("parse_frontmatter", True) if config else True
        self.extract_headings = config.get("extract_headings", True) if config else True
    
    def can_load(self, source: str) -> bool:
        path = Path(source)
        return path.suffix.lower() in self.supported_extensions
    
    async def load(self, source: str) -> AsyncIterator[Document]:
        """Load Markdown file."""
        path = Path(source)
        
        content = path.read_text(encoding="utf-8")
        
        # Parse frontmatter
        metadata = {}
        if self.parse_frontmatter:
            try:
                post = frontmatter.loads(content)
                metadata = post.metadata
                content = post.content
            except Exception:
                # No frontmatter or parse error
                pass
        
        # Add basic metadata
        base_metadata = self.get_metadata(source, content)
        base_metadata.update(metadata)
        
        # Extract headings for structure
        if self.extract_headings:
            headings = self._extract_headings(content)
            base_metadata["headings"] = headings
            base_metadata["heading_count"] = len(headings)
        
        # Convert to HTML for processing
        html = markdown.markdown(content, extensions=["tables", "fenced_code", "toc"])
        soup = BeautifulSoup(html, "html.parser")
        
        # Extract text content
        text = soup.get_text(separator="\n", strip=True)
        
        yield Document(
            id=base_metadata["content_hash"],
            content=text,
            metadata=base_metadata,
        )
    
    def _extract_headings(self, content: str) -> list:
        """Extract headings from markdown."""
        import re
        headings = []
        for match in re.finditer(r'^(#{1,6})\s+(.+)$', content, re.MULTILINE):
            level = len(match.group(1))
            text = match.group(2).strip()
            headings.append({"level": level, "text": text})
        return headings


class MarkdownSectionLoader(BaseLoader):
    """Loader that splits markdown by sections/headings."""
    
    def __init__(self, config=None):
        super().__init__(config)
        self.supported_extensions = [".md", ".markdown"]
        self.min_section_length = config.get("min_section_length", 100) if config else 100
    
    def can_load(self, source: str) -> bool:
        path = Path(source)
        return path.suffix.lower() in self.supported_extensions
    
    async def load(self, source: str) -> AsyncIterator[Document]:
        """Load and split markdown by sections."""
        path = Path(source)
        
        content = path.read_text(encoding="utf-8")
        
        # Parse frontmatter
        metadata = {}
        try:
            post = frontmatter.loads(content)
            metadata = post.metadata
            content = post.content
        except Exception:
            pass
        
        # Split by headings
        sections = self._split_by_headings(content)
        
        base_metadata = self.get_metadata(source, content)
        base_metadata.update(metadata)
        
        for i, section in enumerate(sections):
            if len(section["content"].strip()) < self.min_section_length:
                continue
            
            section_metadata = base_metadata.copy()
            section_metadata.update({
                "section_index": i,
                "section_title": section["title"],
                "section_level": section["level"],
                "parent_title": section.get("parent_title"),
            })
            
            yield Document(
                id=f"{base_metadata['content_hash']}_sec{i}",
                content=section["content"],
                metadata=section_metadata,
            )
    
    def _split_by_headings(self, content: str) -> list:
        """Split markdown content by headings."""
        import re
        
        sections = []
        current_section = {"title": "", "level": 0, "content": "", "parent_title": None}
        heading_stack = []
        
        lines = content.split("\n")
        
        for line in lines:
            heading_match = re.match(r'^(#{1,6})\s+(.+)$', line)
            
            if heading_match:
                # Save previous section
                if current_section["content"].strip():
                    sections.append(current_section)
                
                level = len(heading_match.group(1))
                title = heading_match.group(2).strip()
                
                # Update heading stack
                while heading_stack and heading_stack[-1]["level"] >= level:
                    heading_stack.pop()
                
                parent_title = heading_stack[-1]["title"] if heading_stack else None
                heading_stack.append({"level": level, "title": title})
                
                current_section = {
                    "title": title,
                    "level": level,
                    "content": "",
                    "parent_title": parent_title,
                }
            else:
                current_section["content"] += line + "\n"
        
        # Add last section
        if current_section["content"].strip():
            sections.append(current_section)
        
        return sections