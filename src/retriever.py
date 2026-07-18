"""
retriever.py - Search the vector database for chunks relevant to a question
"""

from src.vectorstore import get_embedding_model, get_collection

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