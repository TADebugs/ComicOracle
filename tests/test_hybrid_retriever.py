from langchain_community.embeddings import FakeEmbeddings
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

from src.retrieval.hybrid_retriever import (
    describe_retrieval_contribution,
    get_bm25_retriever,
    get_hybrid_retriever,
    load_all_documents,
)
from src.retrieval.vector_store import get_vector_store


def test_load_all_documents_returns_every_document_in_the_store(tmp_path):
    store = get_vector_store(str(tmp_path), embedding_function=FakeEmbeddings(size=8))
    store.add_documents(
        [
            Document(page_content="Pikachu is Electric-type.", metadata={"name": "pikachu"}),
            Document(page_content="Bulbasaur is Grass/Poison-type.", metadata={"name": "bulbasaur"}),
        ]
    )

    documents = load_all_documents(store)

    assert len(documents) == 2
    names = {doc.metadata["name"] for doc in documents}
    assert names == {"pikachu", "bulbasaur"}
    contents = {doc.page_content for doc in documents}
    assert "Pikachu is Electric-type." in contents


def test_bm25_retriever_ranks_exact_term_match_first():
    documents = [
        Document(page_content="Pikachu is an Electric-type Pokemon.", metadata={"name": "pikachu"}),
        Document(
            page_content="Bulbasaur is a Grass/Poison-type Pokemon.",
            metadata={"name": "bulbasaur"},
        ),
        Document(page_content="Charizard breathes fire and flies.", metadata={"name": "charizard"}),
    ]
    retriever = get_bm25_retriever(documents, k=1)

    results = retriever.invoke("Electric-type")

    assert len(results) == 1
    assert results[0].metadata["name"] == "pikachu"


def test_hybrid_retriever_surfaces_exact_term_match_via_bm25():
    documents = [
        Document(page_content="Pikachu is an Electric-type Pokemon.", metadata={"name": "pikachu"}),
        Document(
            page_content="Bulbasaur is a Grass/Poison-type Pokemon.",
            metadata={"name": "bulbasaur"},
        ),
        Document(page_content="Charizard breathes fire and flies.", metadata={"name": "charizard"}),
    ]
    # A vector retriever that (for whatever embedding reason) completely misses pikachu -
    # BM25's exact "Electric-type" term match should still pull it into the combined results.
    vector_retriever_that_misses_pikachu = RunnableLambda(
        lambda query: [documents[1], documents[2]]
    )

    hybrid = get_hybrid_retriever(vector_retriever_that_misses_pikachu, documents, k=2)
    results = hybrid.invoke("Electric-type")

    assert any(doc.metadata["name"] == "pikachu" for doc in results)


def test_hybrid_retriever_surfaces_vector_only_match_for_semantic_queries():
    documents = [
        Document(page_content="Pikachu is an Electric-type Pokemon.", metadata={"name": "pikachu"}),
        Document(
            page_content="Raichu evolves from Pikachu and is also Electric-type.",
            metadata={"name": "raichu"},
        ),
        Document(page_content="Charizard breathes fire and flies.", metadata={"name": "charizard"}),
    ]
    # "who is similar to Pikachu" has no BM25 term overlap with any document's exact wording,
    # but a real embedding model would surface raichu as semantically related - simulate that.
    vector_retriever_finds_raichu = RunnableLambda(lambda query: [documents[1]])

    hybrid = get_hybrid_retriever(vector_retriever_finds_raichu, documents, k=2)
    results = hybrid.invoke("who is similar to Pikachu")

    assert any(doc.metadata["name"] == "raichu" for doc in results)


def test_describe_retrieval_contribution_labels_source_per_document():
    pikachu = Document(page_content="Pikachu is Electric-type.", metadata={"name": "pikachu"})
    bulbasaur = Document(page_content="Bulbasaur is Grass-type.", metadata={"name": "bulbasaur"})
    charizard = Document(page_content="Charizard breathes fire.", metadata={"name": "charizard"})

    vector_only = RunnableLambda(lambda query: [pikachu])
    documents = [pikachu, bulbasaur]

    hybrid = get_hybrid_retriever(vector_only, documents, k=1)

    contributions = describe_retrieval_contribution(
        hybrid, "Grass-type", [pikachu, bulbasaur, charizard]
    )

    by_name = {c["content"]: c["source"] for c in contributions}
    assert by_name[pikachu.page_content] == "vector"
    assert by_name[bulbasaur.page_content] == "bm25"
    assert by_name[charizard.page_content] == "neither"


def test_describe_retrieval_contribution_labels_both_when_overlapping():
    pikachu = Document(page_content="Pikachu is Electric-type.", metadata={"name": "pikachu"})
    documents = [pikachu]
    vector_and_bm25_agree = RunnableLambda(lambda query: [pikachu])

    hybrid = get_hybrid_retriever(vector_and_bm25_agree, documents, k=1)

    contributions = describe_retrieval_contribution(hybrid, "Electric-type", [pikachu])

    assert contributions[0]["source"] == "both"


def test_describe_retrieval_contribution_falls_back_to_unknown_for_non_ensemble():
    pikachu = Document(page_content="Pikachu is Electric-type.", metadata={"name": "pikachu"})
    fake_retriever = RunnableLambda(lambda query: [pikachu])

    contributions = describe_retrieval_contribution(fake_retriever, "Electric-type", [pikachu])

    assert contributions == [{"content": pikachu.page_content, "source": "unknown"}]
