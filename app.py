import streamlit as st
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from langchain_openai import OpenAI
import os
from dotenv import load_dotenv
import hashlib

load_dotenv()

# -------------------------------
# Load Embedding Model
# -------------------------------
@st.cache_resource
def load_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

model = load_model()

# -------------------------------
# Extract Text from PDF
# -------------------------------
@st.cache_data
def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        try:
            reader = PdfReader(pdf)
            for page in reader.pages:
                page_text = page.extract_text() or ""
                text += page_text + "\n"
        except Exception as e:
            st.warning(f"Error reading PDF: {str(e)}")
    return text.strip()

# -------------------------------
# Split Text into Chunks
# -------------------------------
@st.cache_data
def get_chunks(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )
    return splitter.split_text(text)

# -------------------------------
# Create FAISS Vector Store
# -------------------------------
@st.cache_data
def create_vector_store(chunks):
    embeddings = model.encode(chunks)
    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings))

    return index, chunks

# -------------------------------
# Search Similar Chunks
# -------------------------------
def search(query, index, chunks):
    query_vector = model.encode([query])
    D, I = index.search(np.array(query_vector), k=3)

    results = [chunks[i] for i in I[0]]
    return results

# -------------------------------
# Generate Answer using OpenAI
# -------------------------------
def generate_answer(context, query):
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return "❌ Please set your **OpenAI API key** in `.env` file or sidebar."
    llm = OpenAI(api_key=api_key, temperature=0)

    prompt = f"""Answer the question based only on the following context.

Context:
{context}

Question: {query}

Answer:"""

    response = llm(prompt)
    return response

# -------------------------------
# Streamlit UI
# -------------------------------
def main():
    st.set_page_config(page_title="RAG Assistant", page_icon="🤖", layout="wide")
    st.title("🤖 RAG - Personal AI Knowledge Assistant")
    st.caption("Upload PDFs and chat with your documents!")

    # Sidebar for config
    with st.sidebar:
        st.header("⚙️ Configuration")
        api_key = st.text_input("OpenAI API Key", type="password", help="Required if not set in .env")
        if api_key:
            os.environ["OPENAI_API_KEY"] = api_key
        st.markdown("---")
        st.markdown("[Streamlit Docs](https://docs.streamlit.io/)")

    # File uploader
    pdf_docs = st.file_uploader("Upload PDF documents", accept_multiple_files=True, type="pdf")

    # Session state for persistence
    if 'index' not in st.session_state:
        st.session_state.index = None
    if 'chunks' not in st.session_state:
        st.session_state.chunks = []

    col1, col2 = st.columns([3,1])
    with col2:
        if pdf_docs:
            process_clicked = st.button("🔄 Process Documents", type="primary", use_container_width=True)
        else:
            process_clicked = False

    if process_clicked:
        with st.spinner("Processing your documents... This may take a moment."):
            text = get_pdf_text(pdf_docs)
            if text.strip():
                chunks = get_chunks(text)
                index, chunks = create_vector_store(chunks)
                st.session_state.index = index
                st.session_state.chunks = chunks
                st.success(f"✅ Successfully processed {len(pdf_docs)} document(s) into {len(chunks)} chunks!")
            else:
                st.session_state.index = None
                st.session_state.chunks = []
                st.error("No text could be extracted from the PDFs.")

    # Status
    if st.session_state.index is not None:
        st.success("📚 Ready to answer questions!")
        col1, col2 = st.columns([4,1])
        with col1:
            query = st.text_input("Ask a question about your documents:", key="query")
        if query:
            with st.spinner("Thinking..."):
                results = search(query, st.session_state.index, st.session_state.chunks)
                context = "\n\n".join(results)
                answer = generate_answer(context, query)

            st.subheader("🤖 Answer:")
            st.markdown(answer)

            with st.expander(f"📖 Source chunks ({len(results)})", expanded=False):
                for i, chunk in enumerate(results, 1):
                    st.markdown(f"**Chunk #{i}:**")
                    st.write(chunk)
    else:
        if pdf_docs:
            st.warning("👆 Click 'Process Documents' to start.")
        else:
            st.info("📤 Upload PDFs above and process to begin.")

if __name__ == "__main__":
    main()

