import pytest
from langchain_core.embeddings import Embeddings

from rag import DocumentIndex, load_document


class CharEmbeddings(Embeddings):
    """Counts characters, so texts that share characters are similar."""

    def embed_query(self, text):
        vector = [0.0] * 512
        for char in text:
            vector[ord(char) % 512] += 1
        return vector

    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]


def test_search_finds_the_matching_file_and_forgets_removed_ones():
    index = DocumentIndex(CharEmbeddings())
    assert index.search("有給休暇") == []

    index.add("a", "holiday.txt", "有給休暇は年20日です。".encode())
    index.add("b", "lunch.md", "Lunch is served at noon.".encode())
    assert index.search("有給休暇は何日", k=1)[0].metadata["source"] == "holiday.txt"

    index.remove("a")
    assert [d.metadata["source"] for d in index.search("有給休暇")] == ["lunch.md"]


def test_long_text_is_split():
    index = DocumentIndex(CharEmbeddings())
    index.add("a", "long.txt", ("これは長い文章です。" * 500).encode())
    results = index.search("文章", k=3)
    assert len(results) == 3
    assert all(len(d.page_content) <= 800 for d in results)


def test_shift_jis_is_decoded():
    assert load_document("a.txt", "日本語".encode("cp932"))[0].page_content == "日本語"


def test_file_without_text_is_rejected():
    with pytest.raises(ValueError):
        load_document("empty.txt", b"  \n")
