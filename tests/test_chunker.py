from langchain_core.documents import Document

from src.ingestion.chunker import chunk_documents


def test_chunk_documents_splits_long_document_and_keeps_metadata():
    long_text = "Tony Stark builds advanced armor suits. " * 200
    document = Document(
        page_content=long_text, metadata={"type": "character", "id": 1, "name": "Iron Man"}
    )

    chunks = chunk_documents([document])

    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.metadata["name"] == "Iron Man"
        assert chunk.metadata["id"] == 1


def test_chunk_documents_leaves_short_document_whole():
    document = Document(
        page_content="Short bio.", metadata={"type": "character", "id": 2, "name": "Ant-Man"}
    )

    chunks = chunk_documents([document])

    assert len(chunks) == 1
    assert chunks[0].page_content == "Short bio."
