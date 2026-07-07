import streamlit as st
from dotenv import load_dotenv

from src.config import get_settings
from src.generation.qa_chain import answer_question
from src.retrieval.vector_store import get_vector_store

load_dotenv()

st.title("ComicOracle")
st.caption("Ask questions about Pokémon.")


@st.cache_resource
def load_vector_store():
    settings = get_settings()
    return get_vector_store(settings.chroma_persist_dir)


vector_store = load_vector_store()
question = st.text_input("Ask a question")

if question:
    with st.spinner("Thinking..."):
        result = answer_question(vector_store, question)
    st.write(result["answer"])
    if result["sources"]:
        st.subheader("Sources")
        for source in result["sources"]:
            st.markdown(f"- **{source['name']}** ({source['source_url']})")
