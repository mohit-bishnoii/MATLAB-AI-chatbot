import logging
import re
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup, Tag
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters.markdown import MarkdownHeaderTextSplitter

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s:%(message)s")

logger = logging.getLogger(__name__)
BASE_URL = "https://in.mathworks.com"
START_PATH = "/help/slrealtime/ug/troubleshooting-basics.html"
MAX_PAGES = 250  # stop after visiting 150 unique pages

visited = set()
pages_to_visit = []
all_texts = []  # tuples (url, markdown_content)

# Initialize open-source embedder and header-based splitter
splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=[("##", "H2"), ("###", "H3")],
    strip_headers=False,
)


# Crawler functions
def fetch_soup(url: str) -> BeautifulSoup:
    try:
        resp = requests.get(url, timeout=20)
        resp.raise_for_status()
        return BeautifulSoup(resp.text, "html.parser")
    except requests.RequestException as e:
        logger.warning(f"Failed to fetch {url}: {e}")
        return None


def extract_page_markdown(soup: BeautifulSoup) -> str:
    """
    Convert main content sections to Markdown,
    preserving header hierarchy.
    """
    content_secs = soup.find_all("section", {"itemprop": "content"})
    md_lines = []

    def walk(node):
        if not isinstance(node, Tag):
            return
        if node.name in ("h2", "h3", "h4"):
            level = int(node.name[1])
            md_lines.append(f"{'#' * level} {node.get_text(' ', strip=True)}")
        elif node.name == "p":
            md_lines.append(node.get_text(" ", strip=True))
        elif node.name == "li":
            md_lines.append(f"- {node.get_text(' ', strip=True)}")
        elif node.name == "pre":
            md_lines.append("```\n" + node.get_text(strip=True) + "\n```")
        for child in node.children:
            walk(child)

    for sec in content_secs:
        walk(sec)

    return "\n\n".join(md_lines)


def find_related_links(soup: BeautifulSoup, base_url: str) -> list[str]:
    """Extract links under 'Related Topics' or 'See Also' sections."""
    related = []

    for header in soup.find_all(
        string=re.compile(r"^(Related Topics|See Also)$", re.IGNORECASE)
    ):
        header_tag = header if isinstance(header, Tag) else header.parent
        block = header_tag.find_next_sibling(
            lambda tag: tag.name in ["ul", "div", "section"]
        )
        if not block:
            continue
        for a in block.find_all("a", href=True):
            full = urljoin(base_url, a["href"])
            parsed = urlparse(full)
            if parsed.scheme == "https" and (parsed.hostname or "").endswith(
                ".mathworks.com"
            ):
                clean = parsed.scheme + "://" + parsed.netloc + parsed.path
                if clean not in visited and clean not in related:
                    related.append(clean)
    return related


def find_all_links(soup: BeautifulSoup, base_url: str) -> list[str]:
    """Extract all in-domain documentation links (anchors) from main content."""
    links = []

    for sec in soup.find_all("section", {"itemprop": "content"}):
        for a in sec.find_all("a", href=True):
            full = urljoin(base_url, a["href"])
            parsed = urlparse(full)
            if parsed.scheme == "https" and (parsed.hostname or "").endswith(
                ".mathworks.com"
            ):
                clean = parsed.scheme + "://" + parsed.netloc + parsed.path
                if clean not in links:
                    links.append(clean)
    return links


# Begin crawl
if __name__ == "__main__":
    start_url = urljoin(BASE_URL, START_PATH)
    pages_to_visit.append(start_url)

    while pages_to_visit and len(visited) < MAX_PAGES:
        url = pages_to_visit.pop(0)
        if url in visited:
            continue
        logger.info(f"Visiting: {url}")
        visited.add(url)

        soup = fetch_soup(url)
        if not soup:
            continue

        # Extract markdown
        md = extract_page_markdown(soup)
        # Extract links: all anchors only for first page; otherwise empty
        page_links = []
        if url == start_url:
            page_links = find_all_links(soup, start_url)
            pages_to_visit.extend(page_links)
        # Enqueue only related/see also links for recursion
        for link in find_related_links(soup, url):
            if link not in visited:
                pages_to_visit.append(link)

        all_texts.append((url, md, page_links))

    logger.info(f"Crawled {len(visited)} pages (limit {MAX_PAGES}).")
    with open("visited.txt", "w") as vf:
        for link in visited:
            vf.write(link + "\n")
    logger.info("Saved visited URLs to visited.txt")

    # Chunk, embed, and store metadata
    from langchain_core.documents import Document

    chunks = []
    for url, md, links in all_texts:
        docs = splitter.split_text(md)
        for doc in docs:
            heading = doc.metadata.get("H3") or doc.metadata.get("H2", "Unknown")
            metadata = {"source": url, "heading": heading}
            if links:
                metadata["links"] = links
            chunks.append(Document(page_content=doc.page_content, metadata=metadata))

    logger.info(f"Prepared {len(chunks)} chunks with metadata.")

    # Build and persist FAISS store
    if not chunks:
        raise RuntimeError("No documentation was retrieved")
    embedder = HuggingFaceEmbeddings(
        model_name="BAAI/bge-base-en-v1.5", model_kwargs={"device": "cpu"}
    )
    db = FAISS.from_documents(chunks, embedder)
    out_dir = str(Path(__file__).resolve().parents[1] / "local_index")
    db.save_local(out_dir)
    logger.info(f"Saved FAISS vector store to {out_dir}")
    print("Done building vector store with correct metadata!")
