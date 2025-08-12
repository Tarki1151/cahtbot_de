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
import json
from pathlib import Path

try:
    import google.generativeai as genai
except Exception:
    genai = None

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
        # Settings
        self.settings_path = Path("./config/settings.json")
        self.settings = self._load_settings()
        self._init_llm_client()
        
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
        """Generate response using selected LLM provider and return prompt/context for UI display."""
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

        provider = (self.settings.get('llm_provider') or 'grok').lower()
        model_name = self.settings.get('llm_model') or (
            'grok-4-latest' if provider == 'grok' else 'gpt-4o-mini' if provider == 'openai' else 'gemini-1.5-flash'
        )

        if provider in ('openai', 'grok'):
            # Use OpenAI compatible client
            base_url = None
            if provider == 'grok':
                base_url = "https://api.x.ai/v1"
            client = self.llm_client  # initialized in _init_llm_client
            response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": "You are an IT support specialist providing helpful and accurate responses based on technical documentation and support tickets. Always respond in Turkish language. Always format your response in Markdown. If you need more information to provide a complete and accurate answer, ask follow-up questions. Be concise but thorough."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.7,
                max_tokens=1000
            )
            answer_text = response.choices[0].message.content
        elif provider == 'gemini':
            if genai is None:
                raise RuntimeError("google-generativeai is not installed. pip install google-generativeai")
            model = genai.GenerativeModel(model_name)
            resp = model.generate_content(prompt)
            answer_text = resp.text
        else:
            raise RuntimeError(f"Unsupported provider: {provider}")

        print(f"=== DEBUG: Raw LLM Response ===")
        print(f"Response: {answer_text}")

        return {"answer": answer_text, "prompt": prompt, "context_text": context_text}

    # Settings management and LLM initialization
    def _load_settings(self):
        defaults = {
            "llm_provider": os.getenv("LLM_PROVIDER", "grok"),
            "llm_model": os.getenv("LLM_MODEL", "grok-4-latest"),
            # For security: do not expose key in GET unless needed; stored locally
            "api_key": os.getenv("GROK_API_KEY", "")
        }
        try:
            if self.settings_path.exists():
                with open(self.settings_path, 'r') as f:
                    data = json.load(f)
                defaults.update({k: v for k, v in data.items() if v is not None})
        except Exception as e:
            print(f"Failed to load settings: {e}")
        self._ensure_settings_dir()
        return defaults

    def _save_settings(self, settings):
        self._ensure_settings_dir()
        try:
            with open(self.settings_path, 'w') as f:
                json.dump({k: ("" if k == 'api_key' and not settings.get(k) else settings.get(k)) for k in ['llm_provider','llm_model','api_key']}, f)
        except Exception as e:
            print(f"Failed to save settings: {e}")

    def _ensure_settings_dir(self):
        self.settings_path.parent.mkdir(parents=True, exist_ok=True)

    def _init_llm_client(self):
        provider = (self.settings.get('llm_provider') or 'grok').lower()
        api_key = self.settings.get('api_key') or (
            os.getenv('OPENAI_API_KEY') if provider == 'openai' else os.getenv('GROK_API_KEY') if provider == 'grok' else os.getenv('GEMINI_API_KEY')
        )
        self.settings['api_key'] = api_key or self.settings.get('api_key') or ''

        if provider in ('openai', 'grok'):
            base_url = None
            if provider == 'grok':
                base_url = "https://api.x.ai/v1"
            self.llm_client = openai.OpenAI(api_key=self.settings['api_key'] or None, base_url=base_url)
        elif provider == 'gemini':
            if genai is None:
                print("[warn] google-generativeai not installed; Gemini provider will fail until installed.")
            else:
                genai.configure(api_key=self.settings['api_key'])
            self.llm_client = None
        else:
            raise RuntimeError(f"Unsupported provider: {provider}")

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
        provider = (rag_system.settings.get('llm_provider') or 'grok').title()
        llm_model = rag_system.settings.get('llm_model') or ''
        embedding_model = 'all-MiniLM-L6-v2'
        languages = ['English', 'German', 'French', 'Spanish', 'Turkish']
        return jsonify({
            'document_count': document_count,
            'embedding_model': embedding_model,
            'llm_provider': provider,
            'llm_model': llm_model,
            'languages': languages
        })
    except Exception as e:
        print(f"Error getting stats: {e}")
        return jsonify({'error': 'An error occurred while fetching stats'}), 500

@app.route('/settings', methods=['GET'])
def get_settings():
    s = rag_system.settings
    return jsonify({
        'llm_provider': s.get('llm_provider'),
        'llm_model': s.get('llm_model'),
        'has_api_key': bool(s.get('api_key'))
    })

@app.route('/settings', methods=['POST'])
def update_settings():
    data = request.json or {}
    provider = data.get('llm_provider') or rag_system.settings.get('llm_provider')
    model = data.get('llm_model') or rag_system.settings.get('llm_model')
    api_key = data.get('api_key') or rag_system.settings.get('api_key')
    rag_system.settings.update({'llm_provider': provider, 'llm_model': model, 'api_key': api_key})
    rag_system._save_settings(rag_system.settings)
    rag_system._init_llm_client()
    return jsonify({'ok': True})

@app.route('/models', methods=['GET'])
def list_models():
    provider = (request.args.get('provider') or rag_system.settings.get('llm_provider') or 'grok').lower()
    result = {'provider': provider, 'models': [], 'from_api': False}
    try:
        if provider in ('openai', 'grok'):
            # Attempt to list via OpenAI-compatible API
            base_url = None
            api_key = rag_system.settings.get('api_key')
            if provider == 'grok':
                base_url = "https://api.x.ai/v1"
                api_key = api_key or os.getenv('GROK_API_KEY')
            else:
                api_key = api_key or os.getenv('OPENAI_API_KEY')
            if api_key:
                client = openai.OpenAI(api_key=api_key, base_url=base_url)
                try:
                    models_obj = client.models.list()
                    ids = [m.id for m in getattr(models_obj, 'data', [])]
                    if ids:
                        result['models'] = ids
                        result['from_api'] = True
                except Exception as e:
                    print(f"[warn] models.list failed for {provider}: {e}")
        elif provider == 'gemini':
            if genai is not None:
                api_key = rag_system.settings.get('api_key') or os.getenv('GEMINI_API_KEY')
                if api_key:
                    try:
                        genai.configure(api_key=api_key)
                        models = list(genai.list_models())
                        ids = []
                        for m in models:
                            try:
                                # Prefer models that support text generation
                                if hasattr(m, 'supported_generation_methods') and 'generateContent' in m.supported_generation_methods:
                                    ids.append(m.name)
                            except Exception:
                                pass
                        if ids:
                            result['models'] = ids
                            result['from_api'] = True
                    except Exception as e:
                        print(f"[warn] Gemini list_models failed: {e}")
    except Exception as e:
        print(f"[warn] list_models unexpected error: {e}")

    # Fallback curated lists
    if not result['models']:
        if provider == 'openai':
            result['models'] = [
                'gpt-4o-mini', 'gpt-4o', 'gpt-4.1-mini', 'gpt-4.1', 'o3-mini'
            ]
        elif provider == 'gemini':
            result['models'] = [
                'gemini-1.5-flash', 'gemini-1.5-pro', 'gemini-1.0-pro'
            ]
        elif provider == 'grok':
            result['models'] = [
                'grok-4-latest', 'grok-2-latest'
            ]
        else:
            result['models'] = []
    return jsonify(result)

if __name__ == '__main__':
    port = int(os.getenv('PORT', 3457))
    debug_mode = os.getenv('FLASK_DEBUG', 'False').lower() == 'true'
    app.run(host='0.0.0.0', port=port, debug=debug_mode)
