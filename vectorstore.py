import os
from google import genai
from google.genai import types
import chromadb
from dotenv import load_dotenv

load_dotenv()
client_genai = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# Set up a local ChromaDB client — this saves to disk automatically
client = chromadb.PersistentClient(path="./chroma_db")

def get_embedding(text):
    """Get an embedding vector for a document chunk."""
    result = client_genai.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT")
    )
    return result.embeddings[0].values

def get_query_embedding(text):
    """Embeddings for a search query use a different task_type than documents."""
    result = client_genai.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY")
    )
    return result.embeddings[0].values

def store_chunks(chunks, collection_name="documents"):
    """Embed each chunk and store it in ChromaDB."""
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass

    collection = client.create_collection(collection_name)

    ids = []
    embeddings = []
    documents = []

    for i, chunk in enumerate(chunks):
        embedding = get_embedding(chunk)
        ids.append(f"chunk_{i}")
        embeddings.append(embedding)
        documents.append(chunk)

    collection.add(ids=ids, embeddings=embeddings, documents=documents)
    return collection

def retrieve_relevant_chunks(query, collection_name="documents", top_k=4):
    """Find the most relevant chunks for a given question."""
    collection = client.get_collection(collection_name)
    query_embedding = get_query_embedding(query)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )
    return results['documents'][0]

if __name__ == "__main__":
    from ingest import load_pdf_text, chunk_text

    text = load_pdf_text("sample.pdf")
    chunks = chunk_text(text)

    print("Storing chunks...")
    store_chunks(chunks)
    print("Done!")

    test_question = "What is this document about?"
    results = retrieve_relevant_chunks(test_question)
    print(f"\nTop chunks for '{test_question}':")
    for r in results:
        print("---")
        print(r[:200])