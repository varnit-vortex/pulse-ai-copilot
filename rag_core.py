# ==============================================================================
# File: rag_core.py
# What this file does in plain English:
# This is PulseAI's "Smart Librarian"!
# It manages ChromaDB (our vector database that stores meaning as numbers) and
# loads a lightweight local AI embedding model (all-MiniLM-L6-v2) completely
# offline so hospital lookups stay fast, private, and free of external leaks.
# ==============================================================================

import os, shutil
from typing import List, Dict, Any, Tuple
import chromadb
import numpy as np

# Force HuggingFace/Transformers offline mode so startups never stall on network checks
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

from sentence_transformers import SentenceTransformer
from knowledge_base import KB_DOCUMENTS
from chunking import chunk_all_documents

CHROMA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'chroma_db')
_EMBED_MODEL = None


# Function: get_embedding_model
# What it does: Loads the sentence-embedding model ONCE and caches it in memory
# ("lazy loading") so we don't reload heavy weights on every single user query.
def get_embedding_model() -> SentenceTransformer:
    """Return a cached singleton SentenceTransformer embedding model."""
    global _EMBED_MODEL
    if _EMBED_MODEL is None:
        try:
            _EMBED_MODEL = SentenceTransformer('all-MiniLM-L6-v2', local_files_only=True)
        except Exception:
            _EMBED_MODEL = SentenceTransformer('all-MiniLM-L6-v2')
    return _EMBED_MODEL


# Class: PulseRAGCore
# What it represents:
# Our complete Vector Retrieval engine! It sets up two ChromaDB collections on
# disk (fixed-size chunks and sentence chunks), converts hospital SOPs into
# embeddings, and fetches the closest matching guidelines for any user query.
class PulseRAGCore:
    """Manages persistent ChromaDB vector collections and semantic guideline retrieval."""

    # Function: __init__
    # What it does: Connects to persistent ChromaDB on disk and automatically indexes
    # the 12 hospital SOPs if the database is empty or force_reindex=True.
    def __init__(self, persist_dir: str=CHROMA_DIR, force_reindex: bool=False):
        """Initialize ChromaDB client, cosine collections, and optional fresh indexing."""
        self.persist_dir = persist_dir
        self.model = get_embedding_model()
        if force_reindex and os.path.exists(self.persist_dir):
            shutil.rmtree(self.persist_dir)
        os.makedirs(self.persist_dir, exist_ok=True)
        self.client = chromadb.PersistentClient(path=self.persist_dir)
        self.fixed_col = self.client.get_or_create_collection(name='pulse_fixed_collection', metadata={'hnsw:space': 'cosine'})
        self.sent_col = self.client.get_or_create_collection(name='pulse_sentence_collection', metadata={'hnsw:space': 'cosine'})
        if self.sent_col.count() == 0 or self.fixed_col.count() == 0:
            self.index_all_documents()

    # Function: index_all_documents
    # What it does: Chops every hospital SOP using chunk_all_documents(), turns each
    # piece into vector numbers, and saves both text + metadata into ChromaDB.
    def index_all_documents(self):
        """Chunk, embed, and store all KB documents into fixed and sentence collections."""
        chunks_map = chunk_all_documents(KB_DOCUMENTS)
        fc = chunks_map['fixed_chunks']
        if fc and self.fixed_col.count() == 0:
            texts = [c['content'] for c in fc]
            embs = self.model.encode(texts).tolist()
            ids = [c['chunk_id'] for c in fc]
            metas = [{'doc_id': c['doc_id'], 'title': c['title']} for c in fc]
            self.fixed_col.add(ids=ids, embeddings=embs, documents=texts, metadatas=metas)
        sc = chunks_map['sentence_chunks']
        if sc and self.sent_col.count() == 0:
            texts = [c['content'] for c in sc]
            embs = self.model.encode(texts).tolist()
            ids = [c['chunk_id'] for c in sc]
            metas = [{'doc_id': c['doc_id'], 'title': c['title']} for c in sc]
            self.sent_col.add(ids=ids, embeddings=embs, documents=texts, metadatas=metas)

    # Function: retrieve
    # What it does: Converts a user question into an embedding vector, searches
    # the selected ChromaDB collection for top_k closest chunks, and converts
    # cosine distance into an intuitive 0.0-1.0 similarity score.
    def retrieve(self, query: str, strategy: str='sentence', top_k: int=3) -> List[Dict[str, Any]]:
        """Query ChromaDB and return top_k ranked chunks with cosine similarity scores."""
        collection = self.sent_col if strategy == 'sentence' else self.fixed_col
        q_emb = self.model.encode([query]).tolist()
        results = collection.query(query_embeddings=q_emb, n_results=top_k)
        retrieved = []
        if results and results.get('documents') and (len(results['documents']) > 0):
            docs = results['documents'][0]
            metas = results['metadatas'][0]
            ids = results['ids'][0]
            distances = results['distances'][0] if 'distances' in results else [0.0] * len(docs)
            for cid, doc_text, meta, dist in zip(ids, docs, metas, distances):
                # Convert cosine distance (0 = identical) into similarity (1 = identical)
                sim = max(0.0, 1.0 - float(dist))
                retrieved.append({'chunk_id': cid, 'doc_id': meta.get('doc_id', 'KB-DOC-001'), 'title': meta.get('title', ''), 'content': doc_text, 'similarity': round(sim, 4)})
        return retrieved


_GLOBAL_RAG = None


# Function: get_rag_core
# What it does: Returns one shared PulseRAGCore instance across the whole app
# so we don't open duplicate database connections.
def get_rag_core() -> PulseRAGCore:
    """Return the singleton PulseRAGCore instance."""
    global _GLOBAL_RAG
    if _GLOBAL_RAG is None:
        _GLOBAL_RAG = PulseRAGCore()
    return _GLOBAL_RAG
