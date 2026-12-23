"""Document loading, chunking and retrieval."""

import io
from pathlib import PurePath

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

SUPPORTED_TYPES = ["pdf", "txt", "md"]

splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=100,
    # Japanese has no spaces, so also break on its punctuation.
    separators=["\n\n", "\n", "。", "、", " ", ""],
    keep_separator="end",
)


class DocumentError(ValueError):
    """A file that cannot be used. The message is a key of i18n.TEXT."""


def _decode(data: bytes) -> str:
    for encoding in ("utf-8-sig", "cp932"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise DocumentError("unknown_encoding")


def load_document(name: str, data: bytes) -> list[Document]:
    """Return the text of a file: one Document per PDF page, else a single one."""
    if PurePath(name).suffix.lower() == ".pdf":
        pages = PdfReader(io.BytesIO(data)).pages
        docs = [
            Document(page.extract_text(), metadata={"source": name, "page": number})
            for number, page in enumerate(pages, start=1)
        ]
    else:
        docs = [Document(_decode(data), metadata={"source": name})]

    docs = [doc for doc in docs if doc.page_content.strip()]
    if not docs:
        raise DocumentError("no_text")
    return docs


class DocumentIndex:
    """In-memory vector index that can add and remove whole files."""

    def __init__(self, embeddings: Embeddings):
        self._store = InMemoryVectorStore(embeddings)
        self._chunk_ids: dict[str, list[str]] = {}

    @property
    def file_ids(self) -> set[str]:
        return set(self._chunk_ids)

    def add(self, file_id: str, name: str, data: bytes) -> None:
        chunks = splitter.split_documents(load_document(name, data))
        self._chunk_ids[file_id] = self._store.add_documents(chunks)

    def remove(self, file_id: str) -> None:
        self._store.delete(self._chunk_ids.pop(file_id))

    def search(self, query: str, k: int = 4) -> list[Document]:
        if not self._chunk_ids:
            return []
        return self._store.similarity_search(query, k=k)


def source_label(doc: Document) -> str:
    page = doc.metadata.get("page")
    return doc.metadata["source"] + (f" (p.{page})" if page else "")
