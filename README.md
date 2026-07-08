# 📄 RAG Document Q&A Bot

Upload any PDF and ask questions about it — answers are grounded in the actual document content using Retrieval-Augmented Generation (RAG).

## How it works
1. PDF is split into overlapping text chunks
2. Each chunk is embedded using Google's Gemini embedding model
3. Embeddings are stored in a local ChromaDB vector database
4. When you ask a question, the most relevant chunks are retrieved and passed to Gemini as context
5. Gemini generates an answer grounded only in the retrieved content — reducing hallucination

## Tech Stack
- **LLM & Embeddings:** Google Gemini API (gemini-2.5-flash, gemini-embedding-001)
- **Vector DB:** ChromaDB
- **UI:** Streamlit
- **PDF Parsing:** pypdf

## Setup
1. Clone this repo
2. `pip install -r requirements.txt`
3. Add your Gemini API key to a `.env` file: `GEMINI_API_KEY=your_key`
4. `streamlit run app.py`

## Demo
![demo](demo.gif)

## Live Demo
[Add your deployed Streamlit link here — we'll get this in the next step]