# IT Support RAG Demo

This is a Retrieval-Augmented Generation (RAG) demo application that uses ChromaDB as a local vector database and the Grok API as the LLM backend. The application processes IT-related datasets from CSV files, embeds them into the vector database, and allows querying with intelligent responses.

## Features

- Loads all CSV files from the `./data` directory
- Embeds text data using the `all-MiniLM-L6-v2` sentence transformer model
- Stores embeddings in a local ChromaDB collection
- Accepts user queries and retrieves relevant documents from ChromaDB
- Uses the Grok API to generate responses based on retrieved context (RAG pattern)
- Web-based frontend interface for easy interaction
- Multilingual support (responses in the same language as the question)

## Prerequisites

- Python 3.10 or higher
- Grok API key (from xAI)

## Installation

1. Install the required dependencies:

```bash
pip install -r requirements.txt
```

2. Set up your API keys in the `.env` file:

```env
GROK_API_KEY=your_grok_api_key_here
```

## Data Loading

Before running the application, you need to load and process the CSV data:

```bash
python load_data.py
```

This script will:
1. Load all CSV files from the `./data` directory
2. Process the text data and create embeddings
3. Store the embeddings in ChromaDB

## Usage

### Web Interface (Recommended)

Run the Flask web application:

```bash
python app.py
```

Then open your browser and navigate to `http://localhost:3456`

### Command Line Interface

Run the demo application:

```bash
python rag_demo.py
```

Enter your IT support questions when prompted. Type 'quit' to exit.

## How It Works

1. **Data Loading**: The application loads all CSV files from the `./data` directory and identifies text columns (subject, body, description, etc.)

2. **Embedding**: Text data is embedded using the `all-MiniLM-L6-v2` sentence transformer model

3. **Storage**: Embeddings are stored in a local ChromaDB collection with metadata

4. **Querying**: When you enter a question:
   - The question is embedded using the same model
   - Similar documents are retrieved from ChromaDB
   - The retrieved context is sent to the Grok API
   - Grok generates a response based on the context in the same language as the question

## Data Format

The application expects CSV files with text columns such as:
- `subject`
- `body`
- `description`
- `text`

All other columns are stored as metadata and can be used for filtering.

## Benefits

- **Reduced Hallucination**: Responses are grounded in actual support ticket data
- **IT Efficiency**: Quick access to relevant solutions and information
- **Scalable**: Can handle large datasets with efficient vector search
- **Interactive**: Real-time querying with contextual responses
- **Web Interface**: User-friendly web interface for easy interaction
- **Multilingual**: Supports queries in multiple languages with responses in the same language
