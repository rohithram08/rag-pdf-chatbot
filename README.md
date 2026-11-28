# rag-pdf-chatbot

An AI-powered RAG-based PDF chatbot that enables intelligent document querying using LangChain, FAISS, HuggingFace sentence embeddings, and Groq LLMs with a Streamlit chat interface.

## Features

- Upload single or multiple PDF files with automatic re-indexing when documents or chunking settings change
- Local embeddings (`sentence-transformers/all-MiniLM-L6-v2`) cached across Streamlit reruns
- FAISS similarity retrieval with configurable Top-K, chunk size, overlap, and LLM temperature
- Dynamic Groq model discovery with streaming answers and expandable source page citations
- Flexible API key configuration via environment variables, `.env`, `.streamlit/secrets.toml`, or the sidebar input

## Setup & Run

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Configure your Groq API key (choose any one method):
   - Set the `GROQ_API_KEY` environment variable
   - Create a `.env` file containing `GROQ_API_KEY=gsk_...`
   - Create `.streamlit/secrets.toml` containing `GROQ_API_KEY = "gsk_..."`
   - Or paste the key directly into the app sidebar

3. Launch the Streamlit app:
   ```bash
   streamlit run app.py
   ```
