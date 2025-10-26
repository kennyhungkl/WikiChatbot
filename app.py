import os
import streamlit as st
from dotenv import load_dotenv
from models import get_llm
from loaders import load_docs, load_docs_spider
from retrieval import build_retriever
from chains import build_retrieval_chain
from langchain_community.document_loaders import WebBaseLoader

# Load environment variables
load_dotenv()
os.environ["AZURE_OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")
os.environ["AZURE_OPENAI_ENDPOINT"] = "https://hkust.azure-api.net"
spider_api_key = os.getenv("SPIDER_API_KEY")

# Set up Streamlit page
st.set_page_config(page_title="Chatbot", page_icon=":robot_face:")
st.title("Chatbot")

# Initialize session state
if "history" not in st.session_state:
    st.session_state.history = []

if "initialized" not in st.session_state:
    st.session_state.initialized = False


def initialize():
    """
    Initializes all the necessary components for the chatbot using modularized helpers.
    """
    with st.spinner("Initializing..."):
        load_dotenv()
        llm = get_llm()
        urls = [
            'https://docs.langchain.com/oss/python/langchain/overview',
            'https://docs.langchain.com/oss/python/langchain/install',
            'https://docs.langchain.com/oss/python/langchain/quickstart',
            'https://docs.langchain.com/oss/python/langchain/philosophy',
            'https://docs.langchain.com/oss/python/langchain/agents',
        ]
        docs = WebBaseLoader(urls).load()
        # Use hybrid retrieval (BM25 + vector) with compression reranker
        retriever = build_retriever(docs, mode="hybrid")
        retrieval_chain = build_retrieval_chain(retriever, llm)

        st.session_state.retrieval_chain = retrieval_chain
        st.session_state.initialized = True
        st.success("Initialization complete!")

if not st.session_state.initialized:
    initialize()

# Display chat history
for message in st.session_state.history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "retrieved_data" in message:
            with st.expander("Retrieved Chunks"):
                for data in message["retrieved_data"]:
                    st.write(data)
        if "sources" in message and message["sources"]:
            st.write("Sources:")
            for source in message["sources"]:
                st.write(source)

# Handle user input
if prompt := st.chat_input("What is up?"):
    st.session_state.history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = st.session_state.retrieval_chain.invoke({"input": prompt})
            st.markdown(response["answer"])
            
            retrieved_data = [doc.page_content for doc in response["context"]]
            with st.expander("Retrieved Chunks"):
                for i, doc in enumerate(response["context"], start=1):
                    snippet = doc.page_content[:500] + ("..." if len(doc.page_content) > 500 else "")
                    meta_bits = []
                    if doc.metadata.get("source"): meta_bits.append(f"source: {doc.metadata['source']}")
                    if doc.metadata.get("chunk_id") is not None: meta_bits.append(f"id: {doc.metadata['chunk_id']}")
                    st.markdown(f"Chunk {i} ({'; '.join(meta_bits)}):\n\n{snippet}")

            sources = sorted(list(set([doc.metadata.get("source") for doc in response["context"] if doc.metadata.get("source")])))
            if sources:
                st.write("Sources:")
                for source in sources:
                    st.write(source)
            st.session_state.history.append({"role": "assistant", "content": response["answer"], "sources": sources, "retrieved_data": retrieved_data})