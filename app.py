from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import os
import pandas as pd
import chromadb
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
import openai
import numpy as np
import glob

# Disable tokenizer parallelism warnings
os.environ["TOKENIZERS_PARALLELISM"] = "false"

class RAGSystem:
    def __init__(self):
        # Load environment variables
        load_dotenv()
        
        # Initialize components
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.chroma_client = chromadb.PersistentClient(path="./chroma_db")
        self.collection = self.chroma_client.get_or_create_collection(name="it_support_tickets")
        
        # Initialize Grok API client (using OpenAI compatible API)
        self.grok_client = openai.OpenAI(
            api_key=os.getenv("GROK_API_KEY"),
            base_url="https://api.x.ai/v1"
        )
        
        # Check if we have data
        if self.collection.count() == 0:
            print("No existing data found. You need to load data first.")
    
    def query_documents(self, query_text, n_results=5):
        """Query documents from ChromaDB"""
        print(f"=== DEBUG: Query Documents ===")
        print(f"Querying documents for: {query_text}")
        
        # Generate embedding for the query
        query_embedding = self.embedding_model.encode([query_text])
        
        print(f"Query embedding shape: {len(query_embedding[0])}")
        
        # Query the collection
        results = self.collection.query(
            query_embeddings=query_embedding.tolist(),
            n_results=n_results,
            include=["documents", "metadatas", "embeddings"]
        )
        
        print(f"Number of results: {len(results['documents'][0]) if results and 'documents' in results and results['documents'] else 0}")
        
        # Add query embedding to results and ensure JSON serializability
        results['query_embedding'] = query_embedding.tolist()[0]
        
        # Convert any numpy arrays to lists for JSON serialization
        if 'embeddings' in results and results['embeddings']:
            # Convert document embeddings to lists if they are numpy arrays
            if isinstance(results['embeddings'][0][0], np.ndarray):
                results['embeddings'] = [doc.tolist() for doc in results['embeddings'][0]]
            else:
                results['embeddings'] = results['embeddings'][0]
        
        return results
    
    def generate_response(self, query, context_docs):
        """Generate response using Grok API and return prompt/context for UI display."""
        # Check if we have relevant context
        has_context = (context_docs and 
                      'documents' in context_docs and 
                      context_docs['documents'] and 
                      len(context_docs['documents'][0]) > 0 and 
                      any(doc.strip() for doc in context_docs['documents'][0]))

        print(f"=== DEBUG: Context Check ===")
        print(f"Has context: {has_context}")

        context_text = ""
        if has_context:
            # Prepare context for the LLM
            context_text = "\n\n".join([doc for doc in context_docs["documents"][0] if doc.strip()])

            # Create prompt with context
            prompt = f"""
            You are an IT support specialist. Use the following retrieved German context to answer the user's question.
            If the context doesn't contain relevant information, provide a general response based on your knowledge.
            Keep your response comprehensive, helpful, and focused on IT support.
            IMPORTANT: Respond in Turkish language.
            IMPORTANT: Format your response in Markdown.
            If you need more specific information to provide a complete and accurate answer, ask follow-up questions.

            Context information:
            {context_text}

            User question: {query}

            Answer in Markdown format in Turkish language:
            """
        else:
            # Create prompt without context
            prompt = f"""
            You are an IT support specialist. Answer the user's question based on your general knowledge.
            Keep your response comprehensive, helpful, and focused on IT support.
            IMPORTANT: Respond in Turkish language.
            IMPORTANT: Format your response in Markdown.
            If you need more specific information to provide a complete and accurate answer, ask follow-up questions.

            User question: {query}

            Answer in Markdown format in Turkish language:
            """

        print(f"=== DEBUG: Prompt Sent to LLM ===")
        print(f"Prompt: {prompt}")

        # Call Grok API
        response = self.grok_client.chat.completions.create(
            model="grok-4-latest",
            messages=[
                {"role": "system", "content": "You are an IT support specialist providing helpful and accurate responses based on technical documentation and support tickets. Always respond in Turkish language. Always format your response in Markdown. If you need more information to provide a complete and accurate answer, ask follow-up questions. Be concise but thorough."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7,
            max_tokens=1000
        )

        answer_text = response.choices[0].message.content
        print(f"=== DEBUG: Raw LLM Response ===")
        print(f"Response: {answer_text}")

        return {"answer": answer_text, "prompt": prompt, "context_text": context_text}

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Initialize RAG system
rag_system = RAGSystem()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/query', methods=['POST'])
def query():
    data = request.json
    query_text = data.get('query')
    
    print(f"=== DEBUG: User Query ===")
    print(f"Query: {query_text}")
    
    if not query_text:
        return jsonify({'error': 'No query provided'}), 400
    
    # Query documents
    results = rag_system.query_documents(query_text)
    
    print(f"=== DEBUG: Query Results ===")
    print(f"Number of results: {len(results['documents'][0]) if results and 'documents' in results and results['documents'] else 0}")
    
    # Generate response and capture prompt/context
    gen = rag_system.generate_response(query_text, results)
    response = gen.get('answer') if isinstance(gen, dict) else gen
    
    print(f"=== DEBUG: LLM Response ===")
    print(f"Response: {response}")
    
    # Prepare sources
    sources = []
    if results and 'metadatas' in results and results['metadatas']:
        for metadata in results['metadatas'][0]:
            sources.append({
                'subject': metadata.get('Subject', 'No subject'),
                'source_file': metadata.get('source_file', 'Unknown'),
                'content': metadata.get('combined_text', '')[:200] + '...'
            })
    
    print(f"=== DEBUG: Sources ===")
    print(f"Number of sources: {len(sources)}")
    
    return jsonify({
        'response': response,
        'prompt': gen.get('prompt') if isinstance(gen, dict) else None,
        'context_text': gen.get('context_text') if isinstance(gen, dict) else None,
        'sources': sources,
        'query_embedding': results.get('query_embedding'),
        'embeddings': results.get('embeddings')
    })

@app.route('/stats', methods=['GET'])
def stats():
    try:
        document_count = rag_system.collection.count()
        return jsonify({
            'document_count': document_count,
            'model_name': 'all-MiniLM-L6-v2',
            'api_name': 'Grok'
        })
    except Exception as e:
        print(f"Error getting stats: {e}")
        return jsonify({'error': 'An error occurred while fetching stats'}), 500

if __name__ == '__main__':
    port = int(os.getenv('PORT', 3457))
    debug_mode = os.getenv('FLASK_DEBUG', 'False').lower() == 'true'
    app.run(host='0.0.0.0', port=port, debug=debug_mode)
