import os
from google import genai
from dotenv import load_dotenv
from vectorstore import retrieve_relevant_chunks

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

def answer_question(question, collection_name="documents"):
    """Retrieve relevant chunks and generate a grounded answer."""
    relevant_chunks = retrieve_relevant_chunks(question, collection_name)
    context = "\n\n---\n\n".join(relevant_chunks)

    prompt = f"""You are a helpful assistant answering questions based ONLY on the provided context below.
If the answer isn't in the context, say "I don't have enough information in this document to answer that."
Do not make up information.

CONTEXT:
{context}

QUESTION: {question}

ANSWER:"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )
    return response.text, relevant_chunks

if __name__ == "__main__":
    question = "What is this document about?"
    answer, sources = answer_question(question)
    print("ANSWER:", answer)
    print("\nSOURCES USED:")
    for s in sources:
        print("---", s[:150])