from langchain_community.embeddings import FakeEmbeddings
from langchain_core.documents import Document

from src.retrieval.retriever import retrieve
from src.retrieval.vector_store import get_vector_store


def test_retrieve_returns_top_k_matches(tmp_path):
    store = get_vector_store(str(tmp_path), embedding_function=FakeEmbeddings(size=32))
    store.add_documents(
        [
            Document(page_content="Iron Man builds armor.", metadata={"name": "Iron Man"}),
            Document(page_content="Thor wields Mjolnir.", metadata={"name": "Thor"}),
        ]
    )

    results = retrieve(store, "armor suit", k=1)

    assert len(results) == 1
