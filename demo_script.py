#!/usr/bin/env python3
"""
Demo script to showcase the RAG system with example queries.
This script demonstrates how the system works without requiring interactive input.
"""

import os
import pandas as pd
import chromadb
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
import openai
import numpy as np
import glob

class RAGDemoScript:
    def __init__(self):
        # Load environment variables
        load_dotenv()
        
        # Initialize components
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.chroma_client = chromadb.PersistentClient(path="./chroma_db_script")
        self.collection = self.chroma_client.get_or_create_collection(name="it_support_tickets_demo")
        
        # Initialize Grok API client (using OpenAI compatible API)
        self.grok_client = openai.OpenAI(
            api_key=os.getenv("GROK_API_KEY"),
            base_url="https://api.x.ai/v1"
        )
    
    def load_csv_files_sample(self, data_dir="./data", sample_size=30):
        """Load a small sample of CSV files from the data directory"""
        csv_files = glob.glob(os.path.join(data_dir, "*.csv"))
        all_data = []
        
        for file_path in csv_files[:2]:  # Only use first 2 files for demo
            print(f"Loading sample from {file_path}...")
            try:
                # Try different encodings
                df = pd.read_csv(file_path, encoding='utf-8')
            except UnicodeDecodeError:
                try:
                    df = pd.read_csv(file_path, encoding='latin-1')
                except:
                    df = pd.read_csv(file_path, encoding='cp1252')
            
            # Take a small sample of the data
            if len(df) > sample_size:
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
    
    def embed_and_store(self, df):
        """Embed text data and store in ChromaDB"""
        print("Embedding text data...")
        
        # Generate embeddings
        embeddings = self.embedding_model.encode(df['combined_text'].tolist())
        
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
        self.collection.add(
            embeddings=embeddings.tolist(),
            documents=documents,
            metadatas=metadatas,
            ids=ids
        )
        
        print(f"Successfully stored {len(documents)} documents in ChromaDB")
    
    def query_documents(self, query_text, n_results=3):
        """Query ChromaDB for relevant documents"""
        print(f"\nQuerying for: {query_text}")
        
        # Generate embedding for query
        query_embedding = self.embedding_model.encode([query_text])
        
        # Search in ChromaDB
        results = self.collection.query(
            query_embeddings=query_embedding.tolist(),
            n_results=n_results
        )
        
        return results
    
    def generate_response(self, query, context_docs):
        """Generate response using Grok API with retrieved context"""
        print("Generating response with Grok API...")
        
        # Prepare context for the LLM
        context_text = "\n\n".join([doc for doc in context_docs["documents"][0]])
        
        # Create prompt with context
        prompt = f"""
        You are an IT support specialist. Use the following retrieved context to answer the user's question.
        If the context doesn't contain relevant information, acknowledge that and provide a general response.
        Keep your response concise and focused on IT support.
        
        Context information:
        {context_text}
        
        User question: {query}
        
        Answer:
        """
        
        # Generate response using Grok API
        try:
            response = self.grok_client.chat.completions.create(
                model="grok-beta",
                messages=[
                    {"role": "system", "content": "You are an IT support specialist providing helpful and accurate responses based on technical documentation and support tickets."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.7,
                max_tokens=300
            )
            
            return response.choices[0].message.content
        except Exception as e:
            print(f"Error generating response with Grok API: {e}")
            return "Sorry, I encountered an error while generating the response."
    
    def run_demo(self):
        """Run the scripted RAG demo with example queries"""
        print("=== IT Support RAG Demo Script ===")
        
        # Check if we already have data in the collection
        if self.collection.count() == 0:
            print("No existing data found. Loading and processing a sample of CSV files...")
            # Load data sample
            df = self.load_csv_files_sample(sample_size=20)  # Very small sample for quick demo
            print(f"Loaded {len(df)} rows from CSV files")
            
            # Embed and store
            self.embed_and_store(df)
        else:
            print(f"Found existing collection with {self.collection.count()} documents")
        
        print("\nRAG system is ready! Running demo queries...\n")
        
        # Example queries for demonstration
        example_queries = [
            "How do I resolve a security breach?",
            "What should I do if I can't access my email?",
            "How to handle server hardware failure?"
        ]
        
        for query in example_queries:
            print("="*60)
            # Retrieve relevant documents
            results = self.query_documents(query)
            
            # Generate response
            response = self.generate_response(query, results)
            
            print(f"\nQuestion: {query}")
            print(f"\nAnswer:\n{response}")
            
            # Show sources
            print("\nRelevant sources:")
            for i, (doc, metadata) in enumerate(zip(results["documents"][0], results["metadatas"][0])):
                source = metadata.get('source_file', 'Unknown')
                # Show first 100 characters of the document
                doc_preview = doc[:100] + "..." if len(doc) > 100 else doc
                print(f"  {i+1}. {source}: {doc_preview}")
            
            print()
        
        print("="*60)
        print("Demo completed successfully!")

if __name__ == "__main__":
    demo = RAGDemoScript()
    demo.run_demo()
