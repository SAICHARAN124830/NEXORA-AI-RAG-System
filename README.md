# NEXORA AI

**Intelligent Document Research & Knowledge Assistant**

A modular Retrieval-Augmented Generation (RAG) system built with Python, Streamlit, PyMuPDF, Sentence Transformers, ChromaDB, BM25, Cross-Encoder reranking, and Ollama (`llama3.2:3b`).

## Frontend

The Streamlit frontend includes an overview, document library, document summarization, AI knowledge chat, document comparison, knowledge analytics, RAG evaluation lab, and settings. It uses reusable glassmorphism components and dark navy/purple/blue styling. Upload, deletion, summarization, comparison, and chat actions use the local RAG backend. Chat retains the conversation for the Streamlit session, shows retrieved excerpts with source pages and original-PDF access, and offers model-generated follow-up questions. Summaries are generated from persisted page-aware chunks; document comparisons retrieve evidence independently from both selected PDFs.

## RAG Backend

- **PDF ingestion** (`backend/ingestion/pdf_extractor.py`, `service.py`): extracts searchable text and document metadata with PyMuPDF, preserves 1-based page numbers, reports scanned/low-text pages, and processes multiple uploads independently. Scanned-only documents are marked failed; OCR is not silently implied.
- **Chunking** (`backend/ingestion/chunker.py`): uses `cl100k_base` tokenization for 500-token windows with 100-token overlap and source page spans.
- **Embeddings and storage** (`backend/embeddings/embedder.py`, `backend/retrieval/vector_store.py`, `database/sqlite_manager.py`): lazily loads `sentence-transformers/all-MiniLM-L6-v2`, persists vectors in ChromaDB and document/chunk metadata in SQLite, deduplicates by SHA-256, and supports deletion.
- **Retrieval** (`backend/retrieval/`): combines cosine semantic search and BM25 keyword search using weighted reciprocal-rank fusion, then reranks candidates with a cross-encoder.
- **Answer generation** (`backend/generation/llm_generator.py`, `backend/rag_pipeline.py`): sends only retrieved excerpts to Ollama `llama3.2:3b`, attaches the real source filename and page span, and refuses to generate an answer when evidence is absent or below the reranker threshold.
- **Document summaries** (`backend/generation/document_summarizer.py`): performs bounded map-reduce summarization over the selected indexed PDF's stored chunks and reports actual page coverage and model latency.
- **Telemetry and evaluation** (`database/sqlite_manager.py`, `backend/evaluation/evaluator.py`): persists RAG chat timings and retrieved source traces; benchmarks dense, BM25, hybrid, and reranked retrieval against user-supplied ground truth using Recall@K, Precision@K, MRR, nDCG@K, and measured latency. Evaluation runs and per-question results are stored in SQLite. Citation accuracy and faithfulness are not reported as measured metrics.
- **Configuration** (`config.py`, `.env.example`): model names, chunk sizing, RRF weights, and evidence threshold can be adjusted for local deployment.

Model weights are loaded on first use and require network access unless already cached. Install and start [Ollama](https://ollama.com/) and pull the configured model with `ollama pull llama3.2:3b`.

## Folder Structure

- `app.py` — Streamlit application entrypoint.
- `config.py` — Centralized `pydantic-settings` configuration loaded from `.env`.
- `frontend/` — Streamlit UI pages, styling, and reusable dashboard components.
- `backend/` — Core RAG orchestration and decoupled subpackages:
  - `backend/ingestion/` — PyMuPDF extraction, token-aware chunking, and multi-PDF ingestion orchestration.
  - `backend/embeddings/` — SentenceTransformer dense embedding generation.
  - `backend/retrieval/` — ChromaDB vector storage, BM25 keyword search, hybrid RRF, and cross-encoder reranking.
  - `backend/generation/` — Ollama grounded answers, document summaries, citations, and no-evidence gating.
  - `backend/rag_pipeline.py` — End-to-end retrieval, reranking, and answer generation.
  - `backend/evaluation/` — Ground-truth retrieval metrics (`Recall@K`, `Precision@K`, `MRR`, `nDCG@K`) and saved benchmark scorecards.
- `database/` — SQLite relational/telemetry database definitions and ChromaDB storage location.
- `documents/` — Local storage for uploaded PDF files.
- `assets/` — Static assets (icons, CSS, branding).
- `tests/` — Automated unit and integration tests (`pytest`).

## Run the application

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
.\.venv\Scripts\pytest.exe
streamlit run app.py
```

Open the local URL printed by Streamlit (typically `http://localhost:8501`). On first ingestion or chat, the embedding and reranker models may download. Scanned-only PDFs are reported as not searchable; OCR is not included.

The evaluation lab accepts JSON case lists or CSV files. Each case must include a question and at least one retrieval label (`expected_doc_id`, `expected_filename`, `expected_page`, or `expected_keywords`). The RAG-vs-normal-LLM arena sends the same question to Ollama once with retrieved evidence and once without PDF context; both responses and their measured generation latencies are saved as an evaluation run.

Run the backend and configuration tests with:

```powershell
.\.venv\Scripts\python.exe -m pytest
```
