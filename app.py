import streamlit as st
import tempfile
import os
from ingest import load_pdf_text, chunk_text
from vectorstore import store_chunks
from query import answer_question

st.set_page_config(page_title="Doc Q&A Bot", page_icon="📄")
st.title("📄 Chat with your PDF")

if "indexed" not in st.session_state:
    st.session_state.indexed = False

uploaded_file = st.file_uploader("Upload a PDF", type="pdf")

if uploaded_file is not None and not st.session_state.indexed:
    with st.spinner("Reading and indexing your document..."):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name

        text = load_pdf_text(tmp_path)
        chunks = chunk_text(text)
        store_chunks(chunks)
        os.unlink(tmp_path)

        st.session_state.indexed = True
        st.session_state.num_chunks = len(chunks)

if st.session_state.indexed:
    st.success(f"✅ Indexed {st.session_state.num_chunks} chunks. Ask away!")

    question = st.text_input("Ask a question about your document:")

    if question:
        with st.spinner("Thinking..."):
            try:
                answer, sources = answer_question(question)
                st.markdown("### Answer")
                st.write(answer)

                with st.expander("📚 Sources used"):
                    for i, s in enumerate(sources):
                        st.markdown(f"**Chunk {i+1}:**")
                        st.text(s[:300] + "...")
            except Exception as e:
                st.error(f"Something went wrong: {e}")

if st.session_state.indexed:
    if st.button("Upload a different document"):
        st.session_state.indexed = False
        st.rerun()