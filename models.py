import os
from dotenv import load_dotenv
from langchain_openai import AzureChatOpenAI
from langchain_community.embeddings import OllamaEmbeddings

# Load environment and propagate required Azure/OpenAI settings
load_dotenv()
os.environ["AZURE_OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")
os.environ["AZURE_OPENAI_ENDPOINT"] = "https://hkust.azure-api.net"


def get_llm():
    """Return the chat LLM configured for the app."""
    return AzureChatOpenAI(
        azure_deployment="gpt-4o-mini",
        api_version="2025-02-01-preview",
    )


def get_embeddings():
    """Return the embedding model used by the retriever (Ollama)."""
    return OllamaEmbeddings(model="llama3.1")