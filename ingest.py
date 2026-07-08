from pypdf import PdfReader

def load_pdf_text(pdf_path):
    """Extract all text from a PDF file."""
    reader = PdfReader(pdf_path)
    full_text = ""
    for page in reader.pages:
        full_text += page.extract_text() + "\n"
    return full_text

def chunk_text(text, chunk_size=500, overlap=50):
    """Split text into overlapping chunks of roughly chunk_size words."""
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks

if __name__ == "__main__":
    test_pdf_path = "sample.pdf"
    text = load_pdf_text(test_pdf_path)
    print(f"Extracted {len(text)} characters")
    
    chunks = chunk_text(text)
    print(f"Created {len(chunks)} chunks")
    print("\n--- First chunk preview ---")
    print(chunks[0][:300])