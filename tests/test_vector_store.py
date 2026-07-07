from langchain_community.embeddings import FakeEmbeddings
from langchain_core.documents import Document

from src.retrieval.vector_store import get_vector_store


def test_get_vector_store_persists_and_retrieves_documents(tmp_path):
    store = get_vector_store(str(tmp_path), embedding_function=FakeEmbeddings(size=32))
    store.add_documents(
        [Document(page_content="Iron Man builds armor.", metadata={"name": "Iron Man"})]
    )

    results = store.similarity_search("armor", k=1)

    assert len(results) == 1
    assert results[0].metadata["name"] == "Iron Man"
