import streamlit as st
from dotenv import load_dotenv

from src.config import get_settings
from src.generation.qa_chain import RETRIEVAL_K, answer_question
from src.observability.tracing import get_langfuse_client
from src.retrieval.hybrid_retriever import get_hybrid_retriever, load_all_documents
from src.retrieval.reranker import get_reranker_model
from src.retrieval.vector_store import get_vector_store

load_dotenv()

st.title("ComicOracle")
st.caption("Ask questions about Pokémon.")


@st.cache_resource
def load_vector_store():
    settings = get_settings()
    return get_vector_store(settings.chroma_persist_dir)


@st.cache_resource
def load_hybrid_retriever(_vector_store):
    vector_retriever = _vector_store.as_retriever(search_kwargs={"k": RETRIEVAL_K})
    documents = load_all_documents(_vector_store)
    return get_hybrid_retriever(vector_retriever, documents, k=RETRIEVAL_K)


@st.cache_resource
def load_reranker_model():
    return get_reranker_model()


@st.cache_resource
def load_langfuse_client():
    settings = get_settings()
    return get_langfuse_client(
        settings.langfuse_public_key, settings.langfuse_secret_key, settings.langfuse_host
    )


vector_store = load_vector_store()
retriever = load_hybrid_retriever(vector_store)
reranker_model = load_reranker_model()
langfuse_client = load_langfuse_client()
question = st.text_input("Ask a question")

if question:
    with st.spinner("Thinking..."):
        result = answer_question(
            vector_store,
            question,
            retriever=retriever,
            reranker_model=reranker_model,
            langfuse_client=langfuse_client,
        )
    st.write(result["answer"])
    if result["sources"]:
        st.subheader("Sources")
        for source in result["sources"]:
            st.markdown(f"- **{source['name']}** ({source['source_url']})")
