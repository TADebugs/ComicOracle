import chromadb
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings

from src.config import get_settings

COLLECTION_NAME = "comicoracle"


def get_vector_store(persist_dir: str, embedding_function: Embeddings | None = None) -> Chroma:
    client = chromadb.PersistentClient(path=persist_dir)
    embeddings = embedding_function or OpenAIEmbeddings(
        model="text-embedding-3-small",
        api_key=get_settings().openai_api_key,
    )
    return Chroma(client=client, collection_name=COLLECTION_NAME, embedding_function=embeddings)