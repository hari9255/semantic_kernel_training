"""
Read PDFs -> chunk with Semantic Kernel's text chunker -> embed with Azure OpenAI
-> upload to Azure AI Search via Semantic Kernel's vector store connector.

Install:
    pip install "semantic-kernel[azure]>=1.34" pypdf python-dotenv

Environment variables (or a .env file):
    AZURE_OPENAI_ENDPOINT=https://<your-aoai>.openai.azure.com/
    AZURE_OPENAI_API_KEY=<key>
    AZURE_OPENAI_EMBEDDING_DEPLOYMENT_NAME=text-embedding-3-small
    AZURE_AI_SEARCH_ENDPOINT=https://<your-search>.search.windows.net
    AZURE_AI_SEARCH_API_KEY=<admin key>
    AZURE_AI_SEARCH_INDEX_NAME=pdf-chunks

Run:
    python pdf_to_azure_search.py ./pdfs
"""

import asyncio
import hashlib
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

from dotenv import load_dotenv
from pypdf import PdfReader

from semantic_kernel.connectors.ai.open_ai import AzureTextEmbedding
from semantic_kernel.connectors.azure_ai_search import AzureAISearchCollection
from semantic_kernel.data.vector import VectorStoreField, vectorstoremodel
from semantic_kernel.text import text_chunker

import os
os.environ["AZURE_AI_SEARCH_ENDPOINT"] = ""
os.environ["AZURE_AI_SEARCH_API_KEY"] = ""

load_dotenv()

# ---- Settings ---------------------------------------------------------------
EMBEDDING_DIMENSIONS = 1536      # 1536 for text-embedding-3-small / ada-002, 3072 for -3-large
MAX_TOKENS_PER_LINE = 100        # first pass: split text into lines
MAX_TOKENS_PER_CHUNK = 500       # second pass: group lines into paragraphs (chunks)
UPLOAD_BATCH_SIZE = 50
INDEX_NAME = os.getenv("AZURE_AI_SEARCH_INDEX_NAME", "pdf-chunks-2")


# ---- Data model (becomes the Azure AI Search index schema) ------------------
@vectorstoremodel(collection_name=INDEX_NAME)
@dataclass
class PdfChunk:
    id: Annotated[str, VectorStoreField("key")]
    content: Annotated[str, VectorStoreField("data", is_full_text_indexed=True)]
    source: Annotated[str, VectorStoreField("data", is_indexed=True)]
    page: Annotated[int, VectorStoreField("data", is_indexed=True)]
    chunk_index: Annotated[int, VectorStoreField("data")]
    # SK fills this in: it embeds the string you put here using the collection's embedding_generator.
    vector: Annotated[
        list[float] | str | None,
        VectorStoreField("vector", dimensions=EMBEDDING_DIMENSIONS),
    ] = None

    def __post_init__(self):
        if self.vector is None:
            self.vector = self.content


# ---- PDF reading + chunking -------------------------------------------------
def read_pdf_pages(path: Path) -> list[tuple[int, str]]:
    """Return [(page_number, text), ...] for pages that contain text."""
    reader = PdfReader(str(path))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append((i, text))
    return pages


def chunk_text(text: str) -> list[str]:
    """Semantic Kernel two-step chunking: text -> lines -> token-bounded paragraphs."""
    lines = text_chunker.split_plaintext_lines(text, MAX_TOKENS_PER_LINE)
    return text_chunker.split_plaintext_paragraph(lines, MAX_TOKENS_PER_CHUNK)


def make_id(source: str, page: int, idx: int) -> str:
    # Azure AI Search keys allow only letters, digits, '_', '-', '=' -> use a hash.
    return hashlib.sha256(f"{source}|{page}|{idx}".encode()).hexdigest()


def build_chunks(pdf_path: Path) -> list[PdfChunk]:
    records = []
    for page_no, page_text in read_pdf_pages(pdf_path):
        for idx, chunk in enumerate(chunk_text(page_text)):
            records.append(
                PdfChunk(
                    id=make_id(pdf_path.name, page_no, idx),
                    content=chunk,
                    source=pdf_path.name,
                    page=page_no,
                    chunk_index=idx,
                )
            )
    return records


# ---- Main -------------------------------------------------------------------
async def main(folder: str) -> None:
    pdfs = sorted(Path(folder).glob("**/*.pdf"))
    if not pdfs:
        print(f"No PDFs found in {folder}")
        return

    embedding_service = AzureTextEmbedding(
        deployment_name="text-embedding-3-small",
        endpoint="",
        api_key="",
        api_version="2024-02-01"
    )

    # Reads AZURE_AI_SEARCH_ENDPOINT / AZURE_AI_SEARCH_API_KEY from the environment.
    async with AzureAISearchCollection[str, PdfChunk](
        record_type=PdfChunk,
        embedding_generator=embedding_service,
    ) as collection:
        await collection.ensure_collection_exists()  # creates the index if missing

        for pdf in pdfs:
            chunks = build_chunks(pdf)
            print(f"{pdf.name}: {len(chunks)} chunks")
            for i in range(0, len(chunks), UPLOAD_BATCH_SIZE):
                batch = chunks[i : i + UPLOAD_BATCH_SIZE]
                await collection.upsert(batch)  # embeds + uploads
                print(f"  uploaded {i + len(batch)}/{len(chunks)}")

        # Quick sanity check: vector search against the new index
        results = await collection.search("What is this document about?", top=3)
        async for r in results.results:
            print(f"[{r.score:.3f}] {r.record.source} p{r.record.page}: {r.record.content[:100]!r}")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "D:/Deloitte-SemanticKernel-AgenticAI/day05/"))