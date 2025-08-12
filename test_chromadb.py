import chromadb
from sentence_transformers import SentenceTransformer

def test_chromadb():
    # Initialize ChromaDB client
    client = chromadb.PersistentClient(path="./chroma_test_db")
    collection = client.get_or_create_collection(name="test_collection")
    
    # Initialize embedding model
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    # Test data
    documents = [
        "The IT system is experiencing a critical security breach",
        "User is unable to access their email account",
        "Server hardware failure causing service disruption",
        "Request for new software installation on employee workstation",
        "Network connectivity issues in the development department"
    ]
    
    # Generate embeddings
    embeddings = model.encode(documents)
    
    # Add to collection
    collection.add(
        embeddings=embeddings.tolist(),
        documents=documents,
        metadatas=[{"source": f"doc_{i}"} for i in range(len(documents))],
        ids=[f"id_{i}" for i in range(len(documents))]
    )
    
    print(f"Added {len(documents)} documents to collection")
    
    # Test query
    query = "What should I do about a security breach?"
    query_embedding = model.encode([query])
    
    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=2
    )
    
    print(f"\nQuery: {query}")
    print("\nResults:")
    for i, (doc, metadata) in enumerate(zip(results["documents"][0], results["metadatas"][0])):
        print(f"  {i+1}. {doc} (from {metadata['source']})")
    
    # Clean up
    client.delete_collection(name="test_collection")
    print("\nTest completed successfully!")

if __name__ == "__main__":
    test_chromadb()
