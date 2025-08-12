import os
import pandas as pd
import chromadb
from sentence_transformers import SentenceTransformer
import glob

def load_csv_files(data_dir="./data", sample_size=None):
    """Load CSV files from the data directory"""
    csv_files = glob.glob(os.path.join(data_dir, "*.csv"))
    all_data = []
    
    for file_path in csv_files:
        print(f"Loading {file_path}...")
        try:
            # Try different encodings
            df = pd.read_csv(file_path, encoding='utf-8')
        except UnicodeDecodeError:
            try:
                df = pd.read_csv(file_path, encoding='latin-1')
            except:
                df = pd.read_csv(file_path, encoding='cp1252')
        
        # Take a sample if specified
        if sample_size and len(df) > sample_size:
            df = df.sample(n=sample_size, random_state=42)
        
        # Identify text columns
        text_columns = []
        for col in df.columns:
            if 'text' in col.lower() or 'description' in col.lower() or 'body' in col.lower() or 'subject' in col.lower():
                text_columns.append(col)
        
        # Combine relevant text columns
        if len(text_columns) > 0:
            df['combined_text'] = df[text_columns].apply(lambda x: ' '.join(x.dropna().astype(str)), axis=1)
            df['source_file'] = os.path.basename(file_path)
            all_data.append(df)
        else:
            print(f"Warning: No text columns found in {file_path}")
    
    if all_data:
        combined_df = pd.concat(all_data, ignore_index=True)
        return combined_df
    else:
        raise ValueError("No valid CSV files with text data found")

def embed_and_store(df, db_path="./chroma_db", collection_name="it_support_tickets"):
    """Embed text data and store in ChromaDB"""
    print("Loading embedding model...")
    embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
    
    print("Embedding text data...")
    # Generate embeddings
    embeddings = embedding_model.encode(df['combined_text'].tolist())
    
    # Initialize ChromaDB client
    chroma_client = chromadb.PersistentClient(path=db_path)
    collection = chroma_client.get_or_create_collection(name=collection_name)
    
    # Prepare documents for ChromaDB
    documents = df['combined_text'].tolist()
    metadatas = []
    ids = []
    
    for i, row in df.iterrows():
        metadata = {}
        # Add all columns as metadata
        for col in df.columns:
            if col not in ['combined_text'] and pd.notna(row[col]):
                # ChromaDB has limitations on metadata values
                metadata[col] = str(row[col])[:500]  # Limit length
        metadatas.append(metadata)
        ids.append(f"doc_{i}")
    
    # Add to ChromaDB collection
    print("Storing embeddings in ChromaDB...")
    collection.add(
        embeddings=embeddings.tolist(),
        documents=documents,
        metadatas=metadatas,
        ids=ids
    )
    
    print(f"Successfully stored {len(documents)} documents in ChromaDB")
    return collection

def main():
    print("=== Loading IT Support Data ===")
    
    # Load data (using a sample for faster processing)
    df = load_csv_files(sample_size=1000)  # Adjust sample size as needed
    print(f"Loaded {len(df)} rows from CSV files")
    
    # Embed and store
    collection = embed_and_store(df)
    
    print(f"\nData loading complete! Collection contains {collection.count()} documents.")
    print("\nYou can now run the web application with: python app.py")

if __name__ == "__main__":
    main()
