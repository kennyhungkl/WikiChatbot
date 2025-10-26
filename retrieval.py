from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.retrievers import ContextualCompressionRetriever, EnsembleRetriever
from langchain.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders.huggingface import HuggingFaceCrossEncoder
from langchain_community.retrievers import BM25Retriever
import models
import re
import jieba


def split_documents(docs):
    """Split documents into chunks and add chunk_id metadata."""
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(docs)
    for idx, d in enumerate(splits):
        d.metadata["chunk_id"] = idx
    return splits


def bm25_tokenize(text: str):
    """Chinese-aware tokenization for BM25: use jieba when Chinese present, else whitespace split."""
    if re.search(r"[\u4e00-\u9fff]", text):
        return list(jieba.cut(text))
    return text.split()


def build_retriever(docs, k: int = 20, mode: str = "hybrid"):
    """Build a retriever with optional full-text (BM25), vector, or hybrid search.
    mode: "vector" for FAISS, "fulltext" for BM25, "hybrid" for ensemble.
    """
    all_splits = split_documents(docs)

    # Vector store retriever with MMR diversification
    embeddings = models.get_embeddings()
    db = FAISS.from_documents(all_splits, embeddings)
    vector_ret = db.as_retriever(search_type="mmr", search_kwargs={"k": k, "fetch_k": max(4*k, 20), "lambda_mult": 0.2})

    # BM25 full-text retriever with custom tokenizer
    bm25_ret = BM25Retriever.from_documents(all_splits, preprocess_func=bm25_tokenize)
    bm25_ret.k = k

    if mode == "fulltext":
        base_ret = bm25_ret
    elif mode == "hybrid":
        # Combine BM25 and vector via weighted ensemble
        base_ret = EnsembleRetriever(retrievers=[bm25_ret, vector_ret], weights=[0.5, 0.5])
    else:
        base_ret = vector_ret

    # Compression using a cross-encoder reranker (LangChain 0.3-compatible imports)
    cross_encoder = HuggingFaceCrossEncoder(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")
    compressor = CrossEncoderReranker(model=cross_encoder, top_n=5)

    return ContextualCompressionRetriever(base_retriever=base_ret, base_compressor=compressor)