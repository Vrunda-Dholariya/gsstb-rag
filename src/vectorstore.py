"""vectorstore.py - This will be turning the chunks into embeddings
and will store in in ChromaDB"""

import chromadb
from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL="all-MiniLM-L6-v2"
DB_PATH="chroma_db"
COLLECTION_NAME="textbooks"

def get_embedding_model():
    """Load the model that convert text into meaning-numbers"""
    return SentenceTransformer(EMBEDDING_MODEL)

def get_collection():
    """Open (or create) our saved database of chunks"""
    client= chromadb.PersistentClient(path=DB_PATH)

    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

def build_index(chunks, batch_size=100):
    """Embed every chunk and save it to ChromaDB"""
    model=get_embedding_model()
    collection=get_collection()

    texts=[chunk["text"] for chunk in chunks]

    print(f"Embedding {len(texts)} chunks (this takes a few minutes)...")
    embeddings=model.encode(texts, show_progress_bar=True, batch_size=32)

    ids=[f"chunk_{i}" for i in range(len(chunks))]
    metadatas=[
        {
            "source": chunk["source"],
            "standard": chunk["standard"],
            "subject": chunk["subject"],
            "page": chunk["page"],
        }
        for chunk in chunks
    ]

    for start in range(0, len(chunks), batch_size):
        end=start+batch_size
        collection.add(
            ids=ids[start:end],
            documents=texts[start:end],
            embeddings=embeddings[start:end].tolist(),
            metadatas=metadatas[start:end],
        )
    print(f"Done! Stored {collection.count()} chunks")