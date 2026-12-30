# PDF Question Answering with RAG

An interactive Python application that turns a text-based PDF into a searchable knowledge source. Ask a question, inspect the retrieved passages, and trace the generated answer back to its source pages. The retrieval and generation pipeline is implemented as separate modules rather than hidden behind a RAG framework.

**Stack:** Python · PyMuPDF · Sentence Transformers · FAISS · Gemini · Streamlit

## Features

- Extract text from an uploaded PDF while preserving page metadata.
- Configure character-based chunk size, overlap and number of retrieved passages in the sidebar.
- Generate 384-dimensional embeddings locally with `all-MiniLM-L6-v2`.
- Rank relevant passages with FAISS and send the question and retrieved context to Gemini.
- Inspect source text, page numbers, retrieval rank and distance alongside the answer.

## Architecture

```mermaid
flowchart LR
    A[PDF] --> B[PyMuPDF extraction]
    B --> C[Overlapping chunks and page metadata]
    C --> D[SentenceTransformer embeddings]
    D --> E[FAISS index]
    Q[Question] --> F[Query embedding]
    F --> E
    E --> G[Top-k chunks]
    G --> H[Grounded prompt]
    Q --> H
    H --> I[Gemini]
    I --> J[Answer and source viewer]
```

PyMuPDF preserves page provenance. Character-based chunking keeps neighboring context. FAISS `IndexFlatL2` ranks normalized embeddings by squared L2 distance. Gemini receives the selected passages and query rather than the full PDF. The prompt asks the model to decline unsupported questions and cite pages; the source viewer lets users inspect the retrieved evidence.

## Quick start

Python 3.10–3.12 recommended. An internet connection is needed for the first embedding-model download and for Gemini generation.

```bash
git clone https://github.com/akshit1904-ui/ai-pdf-rag-system.git
cd ai-pdf-rag-system
python -m venv .venv
```

Activate the environment:

**Windows PowerShell**

```powershell
.\.venv\Scripts\Activate.ps1
```

**macOS/Linux**

```bash
source .venv/bin/activate
```

Install the dependencies and launch:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open <http://localhost:8501>. Provide a Gemini API key in the sidebar or create a local `.env` using `.env.example` as a template. Obtain a key at [Google AI Studio](https://aistudio.google.com/app/apikey). Keep it private; never commit it. Select a Gemini model available to your account in the sidebar.

## Try a sample document

From the repository root, run `python tests/test_stage2.py` to generate `data/test_sample.pdf`. Upload it and try these questions:

| Question | What to inspect |
| --- | --- |
| What is retrieval-augmented generation? | Whether the retrieved context includes the explanation on page 2. |
| What data is used in supervised learning? | Whether page 1 provides supporting evidence. |
| How do I bake chocolate chip cookies? | Whether the answer acknowledges the document lacks this information. |

These are suggested demonstrations, not reported benchmark results.

## Project structure

```text
app.py               Streamlit interface
src/extractor.py     PDF text and page metadata
src/chunker.py       Sliding-window chunking
src/embedder.py      SentenceTransformer embeddings
src/vector_store.py  FAISS indexing and retrieval
src/generator.py     Gemini prompt and answer generation
tests/               Stage-by-stage verification scripts
data/                Sample PDF and generated test artifacts
.env.example         Local API configuration template
requirements.txt     Python dependencies
```

## Verification scripts

Run the following from the repository root, in order. Stage 2 creates the fixture used by later checks. For offline generation checks, run in a clean environment without a real `GEMINI_API_KEY` or a configured `.env`; Stage 5 uses a mocked Gemini response when no live key is detected. The embedding model may still need its first download.

```bash
python tests/test_stage1.py
python tests/test_stage2.py
python tests/test_stage3.py
python tests/test_stage4.py
python tests/test_stage5.py
python tests/test_stage6.py
python tests/test_stage7_end_to_end.py
```

The scripts check dependency imports, extraction and overlap, vector dimensions, retrieval and index persistence, prompt formatting and simulated or live generation, app compilation, and edge cases. Stage 7 checks the pipeline through grounded prompt construction; it does not establish live end-to-end answer accuracy. No measured benchmark is claimed here.

## Current limitations

- Image-only or scanned PDFs need OCR, which is not implemented.
- The current UI indexes one document per session; changing chunking parameters may require reloading the document or session.
- FAISS ranks embeddings, not truth. The prompt and citations help inspect grounding, but cannot guarantee correct answers or citations.
- Gemini receives retrieved PDF passages and the question. Avoid uploading sensitive documents unless you are authorized to send their content to the service. Model availability and quotas depend on the provider.
- Chat history is displayed locally; retrieval and generation currently use the latest question rather than prior conversation turns.

## Next steps

- Build a labeled QA evaluation set and measure retrieval Recall@k, answer grounding and citation correctness.
- Add OCR for scanned PDFs and improve chunking across page boundaries.
- Add continuous integration and publish a short, reproducible demonstration.

---

Portfolio project by [Akshit Upadhyay](https://github.com/akshit1904-ui).
