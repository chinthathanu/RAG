# RAG Chatbot - Personal AI Knowledge Assistant

## Setup

1. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

2. Copy `.env.example` to `.env` and add your OpenAI API key:
   ```
   cp .env.example .env
   ```
   Edit `.env` with your `OPENAI_API_KEY`.

3. Run the app:
   ```
   streamlit run app.py
   ```

## Usage

1. Upload one or more PDF files.
2. Ask questions about the content.
3. View generated answers and source contexts.

## Features

- PDF text extraction
- Semantic chunking and embedding with Sentence Transformers
- FAISS vector search
- OpenAI LLM generation

**Note:** Currently basic version. Enhancements for caching, session state, and UI coming soon.

