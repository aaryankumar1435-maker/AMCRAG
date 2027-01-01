# AMCRAG: Adaptive Multimodal Corrective Retrieval-Augmented Generation

[![Tests](https://img.shields.io/badge/pytest-153%20passed-brightgreen.svg)](#running-tests)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](#)

> **B.Tech Research Project:** AMCRAG combines **dense semantic vector retrieval**, **sparse lexical search (BM25)**, and **image reading with OCR and a vision model (Qwen2.5-VL)**, gated by an **Adaptive Corrective RAG (CRAG) decision policy** to deliver hallucination-resistant, multimodal question answering over research papers and complex PDF reports.

---

## 1. System Architecture & End-to-End Flow

```
[ User Query ]
       │
       ▼
┌─────────────────────────────────────────────────────────────┐
│ 1. Upstream Document Ingestion (Person 1)                   │
│    • PyMuPDF / IBM Docling Text & Table Extractor           │
│    • Sentence-Bounded Sliding Window Chunker                │
│    • 150 DPI Visual Page Rasterizer (PNGs + Manifest)       │
└──────────────┬──────────────────────────────┬───────────────┘
               │                              │
               │ list[DocumentChunk]          │ Page PNG Images
               ▼                              ▼
┌──────────────────────────────┐┌─────────────────────────────┐
│ 2. Text Retrieval (Person 2) ││ 3. Image Reading (Person 3) │
│    • Dense: BGE-base (Qdrant)││    • RapidOCR reads words   │
│    • Sparse: BM25Okapi       ││    • Qwen2.5-VL describes   │
│                              ││      charts and diagrams    │
└──────────────┬───────────────┘└─────────────┬───────────────┘
               │                              │
               │ dense & sparse candidates    │ searchable text from images
               └──────────────┬───────────────┘
                              ▼
┌─────────────────────────────────────────────────────────────┐
│ 4. Reciprocal Rank Fusion (RRF k=60)                        │
│    Combined multi-channel candidates: list[RetrievalResult] │
└─────────────────────────────┬───────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│ 5. CRAG Quality Gatekeeper & Query Correction (Person 4)    │
│    • Rule-based evidence scoring (T5 optional, off)         │
│    • Dual Confidence Thresholds (upper=0.65, lower=0.30)    │
│    • Knowledge Strip Sentence Decomposer                    │
│    • Corrective Query Reformulator (Retry Loop)             │
└──────────────┬──────────────────────────────┬───────────────┘
               │                              │
   needs_correction == True                   │ can_proceed == True
   (Reformulate query & retry)                ▼
                              ┌───────────────────────────────┐
                              │ 6. Generation & API (Person 5)│
                              │    • FastAPI Orchestrator     │
                              │    • Attributed LLM Answer    │
                              └───────────────────────────────┘
```

---

## 2. Repository Layout & Module Directory

All core source code is cleanly packaged under `app/`:

```text
AMCRAG/
├── app/                                # Core Application Package (Single Source of Truth)
│   ├── chunking/                       # [Person 1] Text chunking & token windowing
│   │   └── text_chunker.py
│   ├── crag/                           # [Person 4] CRAG evaluation, decisions, & correction
│   │   ├── controller.py
│   │   ├── correction.py
│   │   ├── decisions.py
│   │   └── evaluator.py
│   ├── extractors/                     # [Person 1] PyMuPDF & Docling PDF parsers
│   │   ├── base.py
│   │   ├── docling_extractor.py
│   │   ├── fallback_extractor.py
│   │   └── pymupdf_extractor.py
│   ├── retrieval/                      # [Person 2] Dense (BGE), Sparse (BM25), & RRF Fusion
│   │   ├── dense_engine.py
│   │   ├── sparse_engine.py
│   │   ├── fusion_engine.py
│   │   ├── hybrid_retriever.py
│   │   └── multimodal_bridge.py
│   ├── schemas/                        # Universal Pydantic v2 data models
│   │   ├── chunk.py
│   │   ├── crag.py
│   │   ├── document.py
│   │   └── retrieval.py
│   └── services/                       # Ingestion pipeline & retrieval bridges
│       ├── image_reader.py             # [Person 3] OCR + Qwen vision model
│       ├── page_renderer.py
│       ├── pipeline.py
│       └── retrieval_bridge.py
│
├── docs/                               # Teammate Reports & Technical Specifications
│   ├── AMCRAG_Central_Project_Documentation.md
│   ├── CRAG_PERSON_4_REPORT_AND_INTEGRATION_GUIDE.md
│   ├── INTEGRATION_PERSON_1.md
│   ├── OM_WORK_PERSON_2.md
│   ├── PERSON_4_INTEGRATION_GUIDE.md
│   └── TEXT_RETRIEVAL_HYBRID_FUSION_SPEC.md
│
├── evaluation/                         # Benchmarking & Metrics
│   ├── crag_benchmark.py               # CRAG recovery & latency evaluation
│   └── reports/
│       └── crag_benchmark_report.json
│
├── tests/                              # Comprehensive Automated Test Suite
│   ├── test_chunking.py / test_chunk_text.py
│   ├── test_image_reader.py
│   ├── test_crag.py
│   ├── test_dense_engine.py / test_sparse_engine.py / test_fusion_engine.py
│   ├── test_docling_extractor.py / test_extractors.py
│   └── test_pipeline.py / test_end_to_end_integration.py
│
├── data/                               # Data directories (uploads, processed, page_images)
├── requirements.txt                    # Unified dependency specification
├── pytest.ini                          # Pytest configuration
└── schemas.py                          # Canonical root contract re-exports
```

---

## 3. Quickstart & Usage

### Installation
```bash
# Clone and enter workspace
git clone https://github.com/sethiakshad/AMCRAG.git
cd AMCRAG

# Install dependencies
pip install -r requirements.txt
```

### 1. Ingest & Process a PDF (Person 1)
```bash
# Process a PDF into chunks and 150 DPI page images
python extract_pdf.py data/sample.pdf
python chunk_text.py data/sample.pdf --chunk-size 500 --chunk-overlap 100
python render_pdf_pages.py data/sample.pdf --dpi 150
```

### 2. Run Hybrid Text Retrieval Simulation (Person 2)
```bash
python verify_pipeline.py
```

### 3. Run CRAG Evaluator & Correction Benchmark (Person 4)
```bash
python evaluation/crag_benchmark.py
```

---

### 4. Run the Web App (Person 5)
Upload documents in the browser, ask questions, and open the exact page behind each answer.

```bash
# Once: install the models (https://ollama.com) and build the frontend (needs Node.js 20.19+)
ollama pull llama3.2
ollama pull qwen2.5vl:3b   # Optional, 3.2 GB: describes charts and diagrams
cd frontend && npm install && npm run build && cd ..

# Start, then open http://127.0.0.1:8000
python -m app.api
```

- **Files:** PDF, Word (`.docx`), Markdown, HTML, text, PNG, and JPG, up to 50 MB each. Paste them, drop them on the page, or use the **+** button.
- **Scans and figures:** when a file is uploaded, RapidOCR reads the words in scanned pages and images, and the vision model describes what figures show. Both are stored as text, searched like the rest, and marked "from an image". Descriptions can be wrong, so check them against the page. Without the vision model, only the words are read.
- **Memory:** while it is in use, the vision model needs about 5 GB of graphics memory and 6 GB of system memory. If Windows runs short, reading images slows down and the page file grows, so keep a few GB free on drive C.
- **Models on another drive:** in the Ollama app, open Settings and change the model location to a folder there. The app's saved location overrides the `OLLAMA_MODELS` environment variable, which only applies when you run `ollama serve` yourself.
- **Storage:** everything is kept in `data/library/`, separate from the command-line output.
- **Settings:** see section 6 of `.env.example` to change the model, or to use Ollama Cloud.
- **Access:** there is no login. The app only accepts connections from this computer unless started with `--host 0.0.0.0`.
- **Search:** BGE + BM25 + CRAG. A BGE reranker and a T5 evaluator are built but switched off, because they did not improve results. See `Architecture.md`, section 9.
- **Accuracy:** `python evaluation/answer_accuracy.py` measures answers from text, and `python evaluation/image_accuracy.py` answers about charts and scans.
- **Frontend development:** keep `python -m app.api` running and start `npm run dev` in `frontend/`.
- **API reference:** http://127.0.0.1:8000/docs

---

## 4. Running Tests

Run the complete automated test suite (153 tests):
```bash
pytest
```

Run specific subsystem tests:
```bash
# Person 1: Document processing & chunking
pytest tests/test_chunk_text.py tests/test_extract_pdf.py

# Person 2: Dense & sparse retrieval, RRF fusion
pytest tests/test_fusion_engine.py tests/test_person2_integration.py

# Person 3: Image reading (OCR + Qwen vision model)
pytest tests/test_image_reader.py

# Person 4: CRAG evaluator, decision engine, & query correction
pytest tests/test_crag.py
```

---

## 5. Teammate Documentation Index

| Teammate | Focus Area | Report / Specification |
| :--- | :--- | :--- |
| **Person 1** | Document Ingestion, PyMuPDF, Docling, & Chunking | [`docs/INTEGRATION_PERSON_1.md`](docs/INTEGRATION_PERSON_1.md) |
| **Person 2** | Dense (BGE), Sparse (BM25), Qdrant, & RRF Fusion | [`docs/OM_WORK_PERSON_2.md`](docs/OM_WORK_PERSON_2.md) |
| **Person 3** | Image Reading with OCR & the Qwen Vision Model | [`Architecture.md`](Architecture.md), Module 3 |
| **Person 4** | CRAG Evaluation, Decision Engine, & Reformulation | [`docs/CRAG_PERSON_4_REPORT_AND_INTEGRATION_GUIDE.md`](docs/CRAG_PERSON_4_REPORT_AND_INTEGRATION_GUIDE.md) |
| **Central** | Complete System Architecture & Contracts Specification | [`docs/AMCRAG_Central_Project_Documentation.md`](docs/AMCRAG_Central_Project_Documentation.md) |
