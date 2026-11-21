"""
AI-Powered PDF Question Answering System (RAG)
Streamlit Interactive Web Application
"""

import os
import sys
from pathlib import Path
import streamlit as st
from dotenv import load_dotenv

# Ensure src modules are resolvable
project_root = Path(__file__).resolve().parent
sys.path.insert(0, str(project_root))

from src.extractor import extract_text_from_pdf
from src.chunker import chunk_text
from src.embedder import Embedder
from src.vector_store import VectorStore
from src.generator import GeminiGenerator

# Load local environment variables from .env if present
load_dotenv(project_root / ".env")

# -----------------------------------------------------------------------------
# Streamlit Page Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="AI PDF QA System (RAG)",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)


# -----------------------------------------------------------------------------
# Cached Resources (Heavy ML Model Initialization)
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_embedder() -> Embedder:
    """
    Loads and caches the SentenceTransformer model in memory.
    @st.cache_resource ensures the model is loaded only ONCE, preventing
    re-initialization latency and memory leaks on every Streamlit UI rerun.
    """
    return Embedder(model_name="sentence-transformers/all-MiniLM-L6-v2")


# -----------------------------------------------------------------------------
# Session State Initialization
# -----------------------------------------------------------------------------
def init_session_state():
    """Initializes persistent application variables across UI interactions."""
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = None
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "processed_pdf_name" not in st.session_state:
        st.session_state.processed_pdf_name = None
    if "doc_metrics" not in st.session_state:
        st.session_state.doc_metrics = {}


init_session_state()

# -----------------------------------------------------------------------------
# Sidebar: Configuration & Document Upload
# -----------------------------------------------------------------------------
with st.sidebar:
    st.title("⚙️ RAG Configuration")
    st.markdown("Control your ingestion pipeline and model parameters.")

    # 1. API Key Configuration
    st.subheader("1. Gemini API Key")
    default_key = os.getenv("GEMINI_API_KEY", "")
    user_api_key = st.text_input(
        "API Key:",
        value=default_key,
        type="password",
        placeholder="Enter your Google Gemini API key...",
        help="Get a free key from https://aistudio.google.com/app/apikey"
    )

    # 2. Model Selection
    st.subheader("2. LLM Model")
    selected_model = st.selectbox(
        "Choose Gemini Model:",
        options=["gemini-2.5-flash", "gemini-1.5-flash", "gemini-1.5-pro"],
        index=0
    )

    # 3. Document Chunking Hyperparameters
    st.subheader("3. Chunking Parameters")
    chunk_size = st.slider(
        "Chunk Size (characters):",
        min_value=200,
        max_value=1000,
        value=450,
        step=50,
        help="Target length of each text chunk. Smaller chunks = higher precision; larger = more context."
    )
    chunk_overlap = st.slider(
        "Chunk Overlap (characters):",
        min_value=0,
        max_value=200,
        value=80,
        step=10,
        help="Overlap between adjacent chunks to prevent cutting sentences across boundaries."
    )

    # 4. Retrieval Settings
    st.subheader("4. Retrieval Settings")
    top_k = st.slider("Top-k Chunks to Retrieve:", min_value=1, max_value=8, value=3)

    st.divider()

    # 5. PDF Upload Section
    st.subheader("📄 Upload Document")
    uploaded_file = st.file_uploader("Upload a PDF file:", type=["pdf"])

    if uploaded_file is not None:
        # Check if this is a newly uploaded file
        if st.session_state.processed_pdf_name != uploaded_file.name:
            with st.spinner("Processing PDF (Extracting -> Chunking -> Indexing)..."):
                try:
                    # Step A: Extract Text
                    pdf_bytes = uploaded_file.read()
                    pages = extract_text_from_pdf(pdf_bytes)

                    # Step B: Chunk Text
                    chunks = chunk_text(pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

                    if len(chunks) == 0:
                        st.error("No extractable text was found in this PDF (might be a scanned image).")
                    else:
                        # Step C: Generate Embeddings
                        embedder = load_embedder()
                        chunk_texts = [c["text"] for c in chunks]
                        embeddings = embedder.embed_texts(chunk_texts, normalize=True)

                        # Step D: Populate FAISS VectorStore
                        vstore = VectorStore(dimension=embedder.embedding_dim, metric="l2")
                        vstore.add_chunks(chunks, embeddings)

                        # Save to session state
                        st.session_state.vector_store = vstore
                        st.session_state.processed_pdf_name = uploaded_file.name
                        st.session_state.doc_metrics = {
                            "pages": len(pages),
                            "chunks": len(chunks),
                            "file_name": uploaded_file.name
                        }
                        st.session_state.chat_history = []  # Reset chat on new PDF
                        st.success(f"Successfully indexed '{uploaded_file.name}'!")

                except Exception as e:
                    st.error(f"Error processing PDF: {e}")

    # Reset / Clear Chat Button
    if st.session_state.chat_history:
        if st.button("🗑️ Clear Chat History", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()

# -----------------------------------------------------------------------------
# Main Chat & QA Interface
# -----------------------------------------------------------------------------
st.header("📄 AI-Powered PDF Question Answering System (RAG)")
st.caption("Grounded, verifiable question answering using PyMuPDF, Sentence Transformers, FAISS & Gemini.")

# If no PDF has been processed yet, show a helpful onboarding view
if st.session_state.vector_store is None:
    st.info("👈 Please upload a PDF in the sidebar to begin asking questions.")
    
    st.markdown("### 🏛️ How This System Works (RAG Pipeline)")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown("**1. Text Extraction**")
        st.caption("PyMuPDF parses native PDF blocks and preserves page-level metadata.")
    with col2:
        st.markdown("**2. Semantic Chunking**")
        st.caption("Sliding-window slicer partitions pages into overlapping segments.")
    with col3:
        st.markdown("**3. FAISS Indexing**")
        st.caption("SentenceTransformers encodes chunks into 384-D vectors in an L2 index.")
    with col4:
        st.markdown("**4. Grounded Generation**")
        st.caption("Gemini generates answers strictly restricted to retrieved sources.")

else:
    # Display Document Overview Badge
    metrics = st.session_state.doc_metrics
    st.markdown(
        f"**Active Document:** `{metrics['file_name']}` &nbsp;|&nbsp; "
        f"**Total Pages:** `{metrics['pages']}` &nbsp;|&nbsp; "
        f"**Indexed Chunks:** `{metrics['chunks']}` &nbsp;|&nbsp; "
        f"**Embedding Model:** `all-MiniLM-L6-v2 (384-D)`"
    )
    st.divider()

    # Display Existing Conversation History
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if "sources" in message and message["sources"]:
                with st.expander(f"📚 View Retrieved Sources ({len(message['sources'])} chunks cited)"):
                    for src in message["sources"]:
                        st.markdown(
                            f"**Page {src['page_number']}** &nbsp;|&nbsp; *Rank {src.get('rank', 'N/A')}* &nbsp;|&nbsp; "
                            f"*L2 Distance: {src.get('score', 0):.4f}*"
                        )
                        st.text(src.get("text", src.get("snippet", "")))
                        st.divider()

    # Chat Input Box
    user_query = st.chat_input("Ask a question about the uploaded document...")

    if user_query:
        # Check API key before proceeding
        active_key = user_api_key or os.getenv("GEMINI_API_KEY")
        if not active_key:
            st.error("⚠️ Gemini API key is missing. Please enter your key in the sidebar or in your `.env` file.")
        else:
            # 1. Render User Message
            st.session_state.chat_history.append({"role": "user", "content": user_query})
            with st.chat_message("user"):
                st.markdown(user_query)

            # 2. Execute RAG Retrieval & Generation
            with st.chat_message("assistant"):
                with st.spinner("Searching document & generating grounded answer..."):
                    try:
                        # Step A: Embed Query
                        embedder = load_embedder()
                        query_vec = embedder.embed_query(user_query, normalize=True)

                        # Step B: Retrieve Top-k Nearest Neighbors from FAISS
                        retrieved_chunks = st.session_state.vector_store.search(query_vec, top_k=top_k)

                        # Step C: Synthesize Answer via Gemini API
                        generator = GeminiGenerator(api_key=active_key, model_name=selected_model)
                        result = generator.generate_answer(user_query, retrieved_chunks)

                        answer_text = result["answer"]
                        st.markdown(answer_text)

                        # Step D: Render Source Citations Accordion
                        if retrieved_chunks:
                            with st.expander(f"📚 View Retrieved Sources ({len(retrieved_chunks)} chunks cited)"):
                                for src in retrieved_chunks:
                                    st.markdown(
                                        f"**Page {src['page_number']}** &nbsp;|&nbsp; *Rank {src['rank']}* &nbsp;|&nbsp; "
                                        f"*L2 Distance: {src['score']:.4f}*"
                                    )
                                    st.text(src["text"])
                                    st.divider()

                        # Step E: Append to Session History
                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": answer_text,
                            "sources": retrieved_chunks
                        })

                    except Exception as e:
                        st.error(f"Error generating answer: {e}")
