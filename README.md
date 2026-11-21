# AI-Powered PDF Question Answering System (RAG)

An enterprise-grade, lightweight Retrieval-Augmented Generation (RAG) system built from scratch in Python to extract, index, and query information from PDF documents with verifiable page citations.

Designed for AI/ML Engineer technical interview demonstration, featuring zero framework black boxes (no LangChain/LlamaIndex) to showcase transparent mastery of low-level vector arithmetic, embeddings, and prompt grounding.

---

## 🏛️ System Architecture

```mermaid
flowchart TD
    subgraph INGESTION["1. Offline / On-Upload Ingestion Pipeline"]
        A["Uploaded PDF Document"] --> B["PyMuPDF (fitz)\nC-based Text Extraction & Page Tracking"]
        B --> C["Sliding-Window Chunker\nConfigurable Size & Overlap with Page Provenance"]
        C --> D["Sentence Transformers (all-MiniLM-L6-v2)\nDense Embedding Generation (384-D, L2 Normalized)"]
        D --> E["FAISS Vector Index (IndexFlatL2)\nBrute-force k-NN with Parallel Metadata Mapping"]
    end

    subgraph RETRIEVAL["2. Online / Query-Time RAG Pipeline"]
        F["User Question"] --> G["Query Embedding\n(Same Transformer Model)"]
        G --> H["k-NN Similarity Search\n(FAISS Vector Index)"]
        E -.-> H
        H --> I["Top-K Retrieved Chunks\n(Context + Provenance)"]
        I --> J["Grounding Prompt Construction\n(System Rules + Delimited Context + Query)"]
        F -.-> J
        J --> K["Google Gemini LLM (gemini-2.5-flash)\nLow Temperature Inference"]
        K --> L["Grounded Answer with Page Citations\n(Streamlit UI Interactive View)"]
    end
```

---

## 🛠️ Tech Stack & Technical Justifications

| Component | Technology | Rationale & Interview Defense |
| :--- | :--- | :--- |
| **PDF Extraction** | `PyMuPDF` (`fitz`) | Written in C (MuPDF library). 10–20x faster than pure-Python parsers (`PyPDF2`/`pdfplumber`), robustly parses fonts, multi-column layouts, and extracts page metadata. |
| **Embeddings** | `sentence-transformers` (`all-MiniLM-L6-v2`) | Produces 384-dimensional dense vectors. Runs locally on CPU (~80MB footprint), eliminating per-token embedding API costs while maintaining high semantic accuracy (MTEB benchmarked). |
| **Vector Store** | `faiss-cpu` (Meta AI) | Industry-standard C++ linear algebra engine for dense retrieval. Uses `IndexFlatL2` for 100% exact recall without lossy quantization. |
| **LLM Reasoning** | `google-genai` (Gemini API) | Ultra-fast inference, high context capacity, generous free tier, and native support for system instructions. |
| **Web Interface** | `Streamlit` | Rapid reactive UI with state management (`st.session_state`) and resource caching (`@st.cache_resource`). |
| **Secrets & Config**| `python-dotenv` | Adheres to 12-Factor App methodology, isolating secrets from version control. |

---

## 📁 Project Directory Structure

```text
ai-pdf-rag-system/
├── .env.example             # Blueprint of required environment variables
├── .gitignore               # Strict exclusion of .env, virtualenvs, *.faiss, and caches
├── requirements.txt         # Pinned dependency specifications
├── README.md                # System documentation & interview guide
├── app.py                   # Streamlit web application & UI coordinator
│
├── src/
│   ├── __init__.py          # Marks src as an importable package
│   ├── extractor.py         # PyMuPDF text & page metadata extraction
│   ├── chunker.py           # Sliding-window text chunker with overlap
│   ├── embedder.py          # SentenceTransformers wrapper & L2 normalizer
│   ├── vector_store.py      # FAISS IndexFlatL2 manager & metadata store
│   └── generator.py         # Gemini prompt grounding & anti-hallucination QA
│
├── tests/
│   ├── __init__.py
│   ├── test_stage1.py       # Environment & package verification
│   ├── test_stage2.py       # PDF extraction & sliding-window chunking
│   ├── test_stage3.py       # Embedding dimensionality & cosine geometry
│   ├── test_stage4.py       # FAISS indexing, k-NN retrieval & persistence
│   ├── test_stage5.py       # Prompt synthesis & Gemini API integration
│   ├── test_stage6.py       # Full system integration simulation
│   └── test_stage7_end_to_end.py # Comprehensive regression & edge-case suite
│
└── data/                    # Storage for sample PDFs & serialized vector indices
```

---

## 🚀 Quick Start & Installation

### 1. Clone & Set Up Environment
```bash
# Clone the repository
git clone https://github.com/your-username/ai-pdf-rag-system.git
cd ai-pdf-rag-system

# Create and activate a Python virtual environment (Python 3.10 - 3.12 recommended)
python -m venv venv
# On Windows:
.\venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Environment Variables
Copy the template and provide your Gemini API key:
```bash
cp .env.example .env
```
Inside `.env`:
```env
GEMINI_API_KEY=your_actual_gemini_api_key_here
GEMINI_MODEL=gemini-2.5-flash
```
*(Get a free API key at [Google AI Studio](https://aistudio.google.com/app/apikey))*

### 3. Launch the Application
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

## 🧪 Automated Test Suite

Each development stage includes an independent verification script:

```bash
# Stage 1: Verify environment and package imports
python tests/test_stage1.py

# Stage 2: Verify PDF parsing and sliding-window chunk overlap
python tests/test_stage2.py

# Stage 3: Verify Sentence Transformer 384-D vector geometry
python tests/test_stage3.py

# Stage 4: Verify FAISS vector indexing & nearest neighbor search
python tests/test_stage4.py

# Stage 5: Verify prompt grounding & Gemini API integration
python tests/test_stage5.py

# Stage 6: Verify full pipeline simulation
python tests/test_stage6.py

# Stage 7: Run complete regression & edge cases (Unicode, blank PDFs, etc.)
python tests/test_stage7_end_to_end.py
```

---

## 🎓 Technical Interview Defense Guide

### 1. Ingestion & Preprocessing
- **Q: Why chunk with overlap?**
  - **A:** Slicing text strictly at fixed boundaries can sever crucial context (e.g. subject in chunk $A$, dependent clause in chunk $B$). Overlap ($50-100$ characters) guarantees that transition boundaries are preserved intact in at least one chunk.
- **Q: What happens if a scanned PDF is uploaded?**
  - **A:** `PyMuPDF` returns an empty string `""` because scanned documents contain raster image pixels rather than embedded glyph font tables. An enterprise system resolves this by applying an OCR layer (e.g., Tesseract or cloud OCR) when extracted character density is below a threshold.

### 2. Vector Embeddings
- **Q: Why Bi-Encoders instead of Cross-Encoders?**
  - **A:** Bi-Encoders (`SentenceTransformer`) encode queries and documents into independent vector spaces. This allows $N$ documents to be embedded once offline and indexed into FAISS ($O(1)$ query search). Cross-encoders perform joint self-attention across `[Query, Document]` pairs, which is too slow ($O(N)$ transformer passes per query) for large candidate sets.
- **Q: Why normalize embeddings to unit length?**
  - **A:** When vectors have unit length ($\|\mathbf{u}\| = \|\mathbf{v}\| = 1$), Euclidean distance is monotonically related to Cosine similarity:
    $$\|\mathbf{u} - \mathbf{v}\|_2^2 = 2 - 2\cos(\theta)$$
    This allows fast Euclidean distance indices (`IndexFlatL2`) to yield mathematically identical rankings to Cosine similarity.

### 3. Vector Indexing (FAISS)
- **Q: Why doesn't FAISS store metadata natively?**
  - **A:** FAISS is written in C++ for maximum floating-point throughput. It allocates contiguous memory blocks for SIMD vector arithmetic. Storing variable-length Python strings or metadata in FAISS would ruin cache locality. We bridge this by maintaining a parallel metadata list in Python where vector index $i$ maps to `metadata[i]`.
- **Q: When would you use `IndexIVFFlat` or `IndexHNSW` instead of `IndexFlatL2`?**
  - **A:** `IndexFlatL2` is brute-force exact search ($O(N \cdot D)$), perfect for single documents or datasets up to $\sim 100{,}000$ vectors. For millions of vectors, `IndexIVFFlat` (Voronoi cell clustering) or `IndexHNSWFlat` (hierarchical navigable small world graphs) provide $O(\log N)$ approximate nearest neighbor search with $<10\text{ms}$ latency.

### 4. Generation & Grounding
- **Q: How do you prevent hallucinations in RAG?**
  - **A:** 
    1. **Strict System Instructions:** Direct the model to answer *strictly* using the provided context and output a specific refusal phrase (*"I cannot find the answer in the provided document."*) if information is absent.
    2. **Low Temperature ($0.1 - 0.2$):** Sharpen the softmax token probability distribution toward high-confidence factual tokens.
    3. **Source Attribution:** Format chunks with explicit page tags (`[Source: Page X]`), forcing the LLM to ground its claims in cited sections.

---

## 🔒 Security Best Practices
- **No Hardcoded Secrets:** API keys are injected via environment variables (`python-dotenv`) or password fields in the UI.
- **`.gitignore` Protection:** Completely prevents accidental commits of `.env`, `venv/`, `__pycache__/`, and temporary FAISS index binaries.
