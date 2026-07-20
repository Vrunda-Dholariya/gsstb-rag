"""
retriever.py - Search the vector database for chunks relevant to a question
"""
import re
from rank_bm25 import BM25Okapi
from src.vectorstore import get_embedding_model, get_collection

# Very common words that carry no topical meaning. Removing them from the
# QUERY stops BM25 from matching chunks purely on filler words.
STOPWORDS = {
    "a", "about", "an", "and", "any", "are", "as", "at", "be", "by", "can",
    "detail", "do", "does", "explain", "for", "from", "give", "how", "i",
    "in", "into", "is", "it", "its", "me", "more", "of", "on", "or",
    "please", "simply", "tell", "that", "the", "their", "them", "then",
    "there", "these", "they", "this", "to", "was", "were", "what", "when",
    "where", "which", "who", "why", "with", "you", "your",
}

def tokenize(text, remove_stopwords=False):
    """Split text into lowercase words, ignoring punctuation."""
    words = re.findall(r"\w+", text.lower())
    if remove_stopwords:
        words = [w for w in words if w not in STOPWORDS]
    return words

def search(query, top_k=5, standard=None, subject=None):
    """Find the top_k chunks most relevant to the query"""
    model=get_embedding_model()
    collection=get_collection()

    # 1. Turn the question into meaning numbers (same model as the chunks!)
    query_embedding=model.encode([query]).tolist()

    # 2. Optional filter: only search within a chosen standard/subject
    where={}
    if standard:
        where["standard"]=standard
    if subject:
        where["subject"]=subject

    # 3. Ask ChromaDB for the closest chunks
    results=collection.query(
        query_embeddings=query_embedding,
        n_results=top_k,
        where=where if where else None,
    )

    # 4. Repackage the results into a clean, easy-to-use list
    chunks=[]
    documents=results["documents"][0]
    metadatas=results["metadatas"][0]
    distances=results["distances"][0]

    for text, meta, distance in zip(documents, metadatas, distances):
        chunks.append({
            "text": text,
            "source": meta["source"],
            "standard": meta["standard"],
            "subject": meta["subject"],
            "page": meta["page"],
            "distance": distance,
        })

    return chunks
_bm25_cache = None


def get_bm25_index():
    """Build the keyword index once, then reuse it."""
    global _bm25_cache
    if _bm25_cache is not None:
        return _bm25_cache

    collection = get_collection()
    data = collection.get(include=["documents", "metadatas"])

    documents = data["documents"]
    metadatas = data["metadatas"]

    tokenized = [tokenize(doc) for doc in documents]
    bm25 = BM25Okapi(tokenized)

    _bm25_cache = (bm25, documents, metadatas)
    return _bm25_cache


def keyword_search(query, top_n=10):
    """Find chunks that share the most keywords with the query."""
    bm25, documents, metadatas = get_bm25_index()

    query_terms = tokenize(query, remove_stopwords=True)
    if not query_terms:
        return []

    scores = bm25.get_scores(query_terms)
    best = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_n]

    # Drop chunks that share no keywords at all - returning noise would dilute
    # the semantic results when they are fused by RRF.
    best = [i for i in best if scores[i] > 0]

    results = []
    for i in best:
        meta = metadatas[i]
        results.append({
            "text": documents[i],
            "source": meta["source"],
            "standard": meta["standard"],
            "subject": meta["subject"],
            "page": meta["page"],
        })
    return results


def hybrid_search(query, top_k=5, top_n=10, rrf_k=60):
    """Combine semantic and keyword search using Reciprocal Rank Fusion."""
    semantic_results = search(query, top_k=top_n)
    keyword_results = keyword_search(query, top_n=top_n)

    points = {}
    chunk_lookup = {}

    for results in (semantic_results, keyword_results):
        for rank, chunk in enumerate(results, start=1):
            key = (chunk["source"], chunk["page"], chunk["text"][:80])
            points[key] = points.get(key, 0) + 1 / (rrf_k + rank)
            chunk_lookup[key] = chunk

    best_keys = sorted(points, key=lambda k: points[k], reverse=True)[:top_k]
    return [chunk_lookup[key] for key in best_keys]

if __name__=="__main__":
    question = "Who won the FIFA World Cup in 2022?"
    results=search(question, top_k=3)

    print(f"Question: {question}")
    for i, chunk in enumerate(results, start=1):
        print(f"---Result {i}---")
        print(f"Source: {chunk['source']} (Std {chunk['standard']} "
            f"{chunk['subject']}, page {chunk['page']})")
        print(f"Distance: {chunk['distance']:.3f}")
        print(f"Text: {chunk['text'][:200]}...")
        print()