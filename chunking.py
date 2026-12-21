# ==============================================================================
# File: chunking.py
# What this file does in plain English:
# AI models cannot digest a huge hospital policy manual in one gulp, so we chop
# big documents into bite-sized pieces ("chunks") before saving them in our
# vector database. Think of this like slicing a long book into index cards so
# the AI can quickly grab the exact paragraph a patient is asking about.
# ==============================================================================

import re
from typing import List, Dict, Any


# Function: chunk_fixed_size_with_overlap
# What it does: Cuts text into equal-sized character slices (like a cookie cutter)
# with a small overlap between neighbors so no important word gets cut in half.
def chunk_fixed_size_with_overlap(text: str, chunk_size: int=220, overlap: int=40) -> List[str]:
    """Split text into fixed-length windows that share an overlapping border."""
    chunks = []
    # How far forward we slide our window after cutting each piece
    stride = chunk_size - overlap
    start = 0
    while start < len(text):
        c = text[start:start + chunk_size].strip()
        if c:
            chunks.append(c)
        start += stride
    return chunks


# Function: chunk_sentence_based
# What it does: Splits text cleanly at full stops, exclamation marks, or question
# marks so every medical rule stays together as a complete, readable sentence.
def chunk_sentence_based(text: str) -> List[str]:
    """Break text along sentence boundaries so medical rules stay intact."""
    sentences = re.split('(?<=[.!?])\\s+', text)
    return [s.strip() for s in sentences if s.strip()]


# Function: chunk_all_documents
# What it does: Loops through every hospital policy document and prepares BOTH
# fixed-size chunks and sentence-based chunks so our RAG engine can compare them.
def chunk_all_documents(docs: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    """Convert raw policy documents into tagged fixed-size and sentence chunk lists."""
    fixed_chunks = []
    sent_chunks = []
    for doc in docs:
        # Strategy A: Fixed-size sliding windows
        fc = chunk_fixed_size_with_overlap(doc['content'])
        for idx, chunk_text in enumerate(fc):
            fixed_chunks.append({'chunk_id': f"{doc['doc_id']}_FIXED_{idx:02d}", 'doc_id': doc['doc_id'], 'title': doc['title'], 'category': doc.get('category', 'General'), 'content': chunk_text})
        # Strategy B: Clean linguistic sentences
        sc = chunk_sentence_based(doc['content'])
        for idx, chunk_text in enumerate(sc):
            sent_chunks.append({'chunk_id': f"{doc['doc_id']}_SENT_{idx:02d}", 'doc_id': doc['doc_id'], 'title': doc['title'], 'category': doc.get('category', 'General'), 'content': chunk_text})
    return {'fixed_chunks': fixed_chunks, 'sentence_chunks': sent_chunks}
