from langchain_community.embeddings import FakeEmbeddings
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from src.generation.qa_chain import answer_question
from src.retrieval.vector_store import get_vector_store


def test_answer_question_returns_answer_and_sources(tmp_path):
    vector_store = get_vector_store(str(tmp_path), embedding_function=FakeEmbeddings(size=32))
    vector_store.add_documents(
        [
            Document(
                page_content="Iron Man: Genius billionaire who builds armor.",
                metadata={"name": "Iron Man", "source_url": "http://x/1"},
            )
        ]
    )
    llm = FakeListChatModel(responses=["Iron Man is a genius billionaire. [1]"])

    result = answer_question(vector_store, "Who is Iron Man?", llm=llm)

    assert result["answer"] == "Iron Man is a genius billionaire. [1]"
    assert result["sources"] == [{"name": "Iron Man", "source_url": "http://x/1"}]
