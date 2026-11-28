"""
HTML/Web document loader.
"""
import httpx
from pathlib import Path
from typing import AsyncIterator, Optional, List
from bs4 import BeautifulSoup
from readability import Document as ReadabilityDoc
import trafilatura

from llm_rag_platform.ingestion.base import BaseLoader, Document


class HTMLLoader(BaseLoader):
    """Loader for HTML files."""
    
    def __init__(self, config=None):
        super().__init__(config)
        self.supported_extensions = [".html", ".htm", ".xhtml"]
        self.extract_main_content = config.get("extract_main_content", True) if config else True
        self.remove_selectors = config.get("remove_selectors", [
            "script", "style", "nav", "header", "footer", "aside",
            ".ads", ".advertisement", ".sidebar", ".navigation",
            "[role='navigation']", "[role='banner']", "[role='contentinfo']"
        ]) if config else True
    
    def can_load(self, source: str) -> bool:
        path = Path(source)
        return path.suffix.lower() in self.supported_extensions
    
    async def load(self, source: str) -> AsyncIterator[Document]:
        """Load HTML file."""
        path = Path(source)
        
        html_content = path.read_text(encoding="utf-8")
        
        soup = BeautifulSoup(html_content, "html.parser")
        
        # Remove unwanted elements
        if self.remove_selectors:
            for selector in self.remove_selectors:
                for elem in soup.select(selector):
                    elem.decompose()
        
        # Extract main content
        if self.extract_main_content:
            # Try readability first
            try:
                doc = ReadabilityDoc(html_content)
                main_html = doc.summary()
                title = doc.title()
                soup = BeautifulSoup(main_html, "html.parser")
            except Exception:
                # Fallback to main content heuristics
                main_content = self._find_main_content(soup)
                if main_content:
                    soup = main_content
        
        # Extract metadata
        metadata = self.get_metadata(source, "")
        metadata.update({
            "title": soup.title.string if soup.title else None,
            "meta_description": self._get_meta_description(soup),
            "meta_keywords": self._get_meta_keywords(soup),
            "language": soup.html.get("lang") if soup.html else None,
        })
        
        # Get text content
        text = soup.get_text(separator="\n", strip=True)
        
        if text.strip():
            metadata.update(self.get_metadata(source, text))
            
            yield Document(
                id=metadata["content_hash"],
                content=text,
                metadata=metadata,
            )
    
    def _find_main_content(self, soup: BeautifulSoup) -> Optional[BeautifulSoup]:
        """Heuristic to find main content area."""
        # Common main content selectors
        selectors = [
            "main",
            "article",
            "[role='main']",
            "#main",
            "#content",
            ".main-content",
            ".content",
            ".post-content",
            ".entry-content",
        ]
        
        for selector in selectors:
            elem = soup.select_one(selector)
            if elem:
                return elem
        
        # Fallback: largest text container
        max_text = ""
        best_elem = None
        for elem in soup.find_all(["div", "section", "article"]):
            text = elem.get_text(strip=True)
            if len(text) > len(max_text):
                max_text = text
                best_elem = elem
        
        return best_elem
    
    def _get_meta_description(self, soup: BeautifulSoup) -> Optional[str]:
        """Extract meta description."""
        for selector in [
            'meta[name="description"]',
            'meta[property="og:description"]',
            'meta[name="twitter:description"]',
        ]:
            elem = soup.select_one(selector)
            if elem and elem.get("content"):
                return elem["content"]
        return None
    
    def _get_meta_keywords(self, soup: BeautifulSoup) -> Optional[str]:
        """Extract meta keywords."""
        elem = soup.select_one('meta[name="keywords"]')
        if elem and elem.get("content"):
            return elem["content"]
        return None


class WebLoader(BaseLoader):
    """Loader for web URLs."""
    
    def __init__(self, config=None):
        super().__init__(config)
        self.supported_extensions = []  # URLs don't have extensions
        self.timeout = config.get("timeout", 30) if config else 30
        self.max_depth = config.get("max_depth", 1) if config else 1
        self.follow_links = config.get("follow_links", False) if config else False
        self.rate_limit = config.get("rate_limit", 10) if config else 10
        self.extract_main_content = config.get("extract_main_content", True) if config else True
    
    def can_load(self, source: str) -> bool:
        return source.startswith(("http://", "https://"))
    
    async def load(self, source: str) -> AsyncIterator[Document]:
        """Load web page."""
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            try:
                response = await client.get(source)
                response.raise_for_status()
                html_content = response.text
            except Exception as e:
                # Yield error document
                metadata = self.get_metadata(source, "")
                metadata["error"] = str(e)
                metadata["url"] = source
                yield Document(
                    id=f"error_{hash(source)}",
                    content=f"Failed to load: {e}",
                    metadata=metadata,
                )
                return
        
        # Use trafilatura for best extraction
        extracted = trafilatura.extract(
            html_content,
            include_comments=False,
            include_tables=True,
            include_links=True,
            deduplicate=True,
            output_format="txt",
        )
        
        if not extracted:
            # Fallback to BeautifulSoup
            soup = BeautifulSoup(html_content, "html.parser")
            text = soup.get_text(separator="\n", strip=True)
        else:
            text = extracted
        
        # Extract metadata
        soup = BeautifulSoup(html_content, "html.parser")
        metadata = self.get_metadata(source, text)
        metadata.update({
            "url": source,
            "title": soup.title.string if soup.title else None,
            "meta_description": self._get_meta_description(soup),
            "status_code": 200,
        })
        
        if text.strip():
            yield Document(
                id=metadata["content_hash"],
                content=text,
                metadata=metadata,
            )
    
    def _get_meta_description(self, soup: BeautifulSoup) -> Optional[str]:
        for selector in [
            'meta[name="description"]',
            'meta[property="og:description"]',
            'meta[name="twitter:description"]',
        ]:
            elem = soup.select_one(selector)
            if elem and elem.get("content"):
                return elem["content"]
        return None


class WebCrawlerLoader(BaseLoader):
    """Crawler that follows links up to max_depth."""
    
    def __init__(self, config=None):
        super().__init__(config)
        self.supported_extensions = []
        self.timeout = config.get("timeout", 30) if config else 30
        self.max_depth = config.get("max_depth", 2) if config else 2
        self.max_pages = config.get("max_pages", 100) if config else 100
        self.allowed_domains = config.get("allowed_domains", []) if config else []
        self.excluded_patterns = config.get("excluded_patterns", [
            r".*\.(pdf|doc|docx|xls|xlsx|zip|rar|exe|dmg|pkg)$",
            r".*\?(utm_|fbclid|gclid)",
            r".*#.*",
        ]) if config else []
    
    def can_load(self, source: str) -> bool:
        return source.startswith(("http://", "https://"))
    
    async def load(self, source: str) -> AsyncIterator[Document]:
        """Crawl website and yield documents."""
        import re
        from urllib.parse import urljoin, urlparse
        
        base_domain = urlparse(source).netloc
        visited = set()
        to_visit = [(source, 0)]
        page_count = 0
        
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            while to_visit and page_count < self.max_pages:
                url, depth = to_visit.pop(0)
                
                if url in visited or depth > self.max_depth:
                    continue
                
                # Check domain
                parsed = urlparse(url)
                if self.allowed_domains and parsed.netloc not in self.allowed_domains:
                    continue
                
                # Check excluded patterns
                excluded = False
                for pattern in self.excluded_patterns:
                    if re.search(pattern, url):
                        excluded = True
                        break
                if excluded:
                    continue
                
                visited.add(url)
                
                try:
                    response = await client.get(url)
                    response.raise_for_status()
                except Exception:
                    continue
                
                # Extract content
                extracted = trafilatura.extract(
                    response.text,
                    include_comments=False,
                    include_tables=True,
                    output_format="txt",
                )
                
                if not extracted:
                    soup = BeautifulSoup(response.text, "html.parser")
                    text = soup.get_text(separator="\n", strip=True)
                else:
                    text = extracted
                
                if text.strip():
                    soup = BeautifulSoup(response.text, "html.parser")
                    metadata = self.get_metadata(url, text)
                    metadata.update({
                        "url": url,
                        "title": soup.title.string if soup.title else None,
                        "depth": depth,
                    })
                    
                    yield Document(
                        id=metadata["content_hash"],
                        content=text,
                        metadata=metadata,
                    )
                    page_count += 1
                
                # Find links for next level
                if depth < self.max_depth:
                    soup = BeautifulSoup(response.text, "html.parser")
                    for link in soup.find_all("a", href=True):
                        next_url = urljoin(url, link["href"])
                        next_url = next_url.split("#")[0]  # Remove fragment
                        if next_url not in visited:
                            to_visit.append((next_url, depth + 1))