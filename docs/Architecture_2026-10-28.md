# AMCRAG: Adaptive Multimodal Corrective Retrieval-Augmented Generation
## System Architecture, Technical Design & Engineering Guide

> **Project Name:** AMCRAG (AMC-RAG)  
> **Core Purpose:** High-accuracy question answering over complex PDF document collections containing text, tables, figures, charts, and diagrams.  
> **Guiding Philosophy:** Retrieve from multiple modalities, fuse intelligently, check quality before answering, correct mistakes automatically, and never hallucinate.

---

## 1. Project at a Glance (In Simple Words)

Most traditional RAG (Retrieval-Augmented Generation) systems work like a student who only reads the text of a textbook while ignoring all the pictures, charts, and diagrams. If an exam question asks about a bar chart or an income table, that student fails. Furthermore, if traditional RAG finds irrelevant text, it blindly passes that bad text to the AI, causing the AI to make things up (**hallucinate**).

**AMCRAG fixes this by acting like a team of experts:**
1. **The Scanner (Ingestion):** Reads the PDF, extracts clean text, and takes high-resolution pictures of every page.
2. **The Detective (Hybrid Search):** Uses both semantic understanding (meaning) and keyword matching (exact terms) to find text passages.
3. **The Eyes (ColPali Visual Search):** Looks at the pages visually to understand charts, diagrams, tables, and layouts that plain text search misses.
4. **The Judge (CRAG Evaluator):** Inspects the retrieved evidence before answering. It asks: *"Is this evidence actually relevant and sufficient?"*
   - If **Yes (CORRECT)**: Proceeds to answer.
   - If **Ambiguous (AMBIGUOUS)**: Checks additional evidence or retries.
   - If **No (INCORRECT)**: Rewrites the search query and searches again.
   - If **Still Missing**: Refuses to answer rather than inventing false facts.
5. **The Author (LLM Generation):** Writes a clear, grounded answer that explicitly cites which document and page each fact came from (e.g. `[E1]`, `[E2]`).

---

## 2. High-Level System Architecture

Here is the complete data flow from PDF upload to final answer generation:

```mermaid
flowchart TD
    subgraph Ingestion ["1. Document Ingestion & Indexing"]
        PDF["User PDF Documents"]
        Splitter["Text Extraction & Chunking (PyMuPDF / Docling)"]
        Renderer["Page Image Renderer (150 DPI PNGs)"]
        
        PDF --> Splitter
        PDF --> Renderer
        
        Splitter --> Chunks["Text Chunks (800 chars, 150 overlap)"]
        Renderer --> PageImages["Page Images (data/page_images)"]
        
        Chunks --> DenseIndex["BGE Dense Index (Qdrant: 768-dim)"]
        Chunks --> SparseIndex["BM25 Sparse Index (Term Frequencies)"]
        PageImages --> VisualIndex["ColPali Visual Index (Qdrant: Multi-Vector)"]
    end

    subgraph QueryPipeline ["2. Adaptive Query & Retrieval Engine"]
        UserQuery["User Natural Language Query"]
        Router["Adaptive Query Router & Feature Classifier"]
        
        UserQuery --> Router
        Router -->|"Text Semantics"| DenseSearch["Dense Search (BAAI/bge-base-en-v1.5)"]
        Router -->|"Exact Keywords / IDs"| SparseSearch["BM25Okapi Sparse Search"]
        Router -->|"Charts / Tables / Layout"| VisualSearch["ColPali Search (vidore/colpali-v1.2)"]
        
        DenseIndex -.-> DenseSearch
        SparseIndex -.-> SparseSearch
        VisualIndex -.-> VisualSearch
    end

    subgraph FusionRerank ["3. Multi-Channel Fusion & Reranking"]
        DenseSearch --> RRF["Reciprocal Rank Fusion (RRF k=60)"]
        SparseSearch --> RRF
        VisualSearch --> RRF
        
        RRF --> FusedPool["Unified Candidate Pool"]
        FusedPool --> CrossEncoder["BGE Cross-Encoder Reranker (bge-reranker-base)"]
        CrossEncoder --> TopCandidates["Top-K Evaluated Candidates"]
    end

    subgraph CRAGGate ["4. Corrective RAG (CRAG) Quality Gate"]
        TopCandidates --> Evaluator["T5-Large CRAG Evaluator (Mindie/CRAG-Evaluator)"]
        Evaluator --> DecisionBranch{"Evidence Quality Assessment"}
        
        DecisionBranch -->|"Score >= 0.65"| Confirmed["CORRECT: High Confidence"]
        DecisionBranch -->|"0.30 <= Score < 0.65"| Ambiguous["AMBIGUOUS: Borderline"]
        DecisionBranch -->|"Score < 0.30"| Incorrect["INCORRECT: Irrelevant Evidence"]
        
        Ambiguous -->|"Retry Once"| Reformulator["Query Reformulation & Strip Extraction"]
        Incorrect --> Reformulator
        
        Reformulator -->|"Attempt < Max (2)"| Router
        Reformulator -->|"Exhausted & Insufficient"| SafeHalt["Zero-Hallucination Safe Refusal (< 1ms)"]
    end

    subgraph Generation ["5. Context Assembly & Answer Generation"]
        Confirmed --> ContextBuilder["Context Builder & Token Budget Manager"]
        ContextBuilder --> GroundedPrompt["Grounded Prompt with [E1], [E2] Labels"]
        
        GroundedPrompt --> LLM{"Answer Generator"}
        LLM -->|"Cloud / Fast"| Ollama["Ollama Cloud (gemma4:31b)"]
        LLM -->|"Native Multimodal"| Gemini["Google Gemini (gemini-1.5-flash)"]
        LLM -->|"Testing / CI"| Mock["Deterministic Mock Generator"]
        
        Ollama --> FinalResponse["Grounded Answer + Source Citations + Latency Waterfall"]
        Gemini --> FinalResponse
        Mock --> FinalResponse
        SafeHalt --> FinalResponse
    end
```

---

## 3. Subsystem Breakdown (Module by Module)

### Module 1: Document Processing & Ingestion (Person 1)
- **Files:** `app/extractors/`, `app/services/page_renderer.py`, `chunk_text.py`
- **What it does:**
  - Takes raw PDF files uploaded through the UI/API.
  - Detects whether the PDF is a digital text document or a scanned image using character-density heuristics (`ocr_min_chars_per_page = 40`).
  - Extracts text using **PyMuPDF** (`fitz`) with fallback support for **IBM Docling** for deep table and reading order extraction.
  - Splits text into standardized chunks of 800 characters with 150-character sliding overlaps to preserve sentence boundaries.
  - Concurrently renders every PDF page into a 150 DPI PNG image stored in `data/page_images/` for visual inspection.

### Module 2: Hybrid Text Retrieval (Person 2)
- **Files:** `app/retrieval/dense_engine.py`, `app/retrieval/sparse_engine.py`, `app/retrieval/hybrid_retriever.py`
- **What it does:**
  - **Dense Engine:** Encodes text chunks into 768-dimensional vectors using `BAAI/bge-base-en-v1.5` and indexes them in a local or remote **Qdrant** collection (`amc_rag_text_chunks`).
  - **Sparse Engine:** Builds an in-memory **BM25Okapi** inverted index over normalized lexical tokens.
  - Why both? Dense search understands synonyms (e.g. *"cardiovascular disorder"* $\to$ *"heart attack"*), while sparse search guarantees exact hits on serial numbers, acronyms, and product codes (e.g. *"Form 10-K Section 404"*).

### Module 3: Multimodal Document Retrieval & Reranker (Person 3)
- **Files:** `app/colpali/colpali_model.py`, `app/colpali/colpali_indexer.py`, `app/colpali/colpali_retriever.py`, `app/colpali/colpali_reranker.py`
- **What it does:**
  - Employs **ColPali** (`vidore/colpali-v1.2`), a late-interaction vision-language model based on Google's PaliGemma-3B.
  - Embeds full PDF page images as a grid of ~1024 patch vectors (128-dim each) and text queries as ~32 token vectors.
  - Uses the **MaxSim** operator to score query-to-page visual relevance without needing OCR.
  - Takes candidates from all retrieval streams and executes **Cross-Encoder Reranking** using `BAAI/bge-reranker-base` to produce joint query-passage relevance scores.

### Module 4: Corrective RAG Quality Gate (Person 4)
- **Files:** `app/crag/evaluator.py`, `app/crag/decisions.py`, `app/crag/correction.py`, `app/crag/controller.py`
- **What it does:**
  - Evaluates retrieved candidates using a fine-tuned T5-Large model (`Mindie/CRAG-Evaluator`).
  - Classifies evidence into three states using dynamic thresholds:
    1. **`CORRECT` ($\ge 0.65$):** Evidence is solid; proceed to generation.
    2. **`AMBIGUOUS` ($0.30 - 0.65$):** Borderline relevance; triggers a single targeted retry.
    3. **`INCORRECT` ($< 0.30$):** Evidence is irrelevant; triggers query reformulation and re-retrieval.
  - If repeated retrieval attempts fail to surface adequate evidence, CRAG halts execution immediately with an honest refusal, preventing the LLM from hallucinating.

### Module 5: Context Assembly & Generation (Person 5)
- **Files:** `app/context_builder/`, `app/services/generator.py`, `app/services/orchestrator.py`
- **What it does:**
  - Normalizes and deduplicates text chunks and visual page references.
  - Enforces strict token budgeting so context fits cleanly within the LLM's context window.
  - Labels evidence blocks explicitly with bracketed tags: `[E1]`, `[E2]`, `[E3]`.
  - Dispatches to **Ollama Cloud** (`gemma4:31b`), **Google Gemini** (`gemini-1.5-flash`), or a local mock for testing.
  - Streams response tokens to the frontend in real time using Server-Sent Events (SSE).

### Module 6: Web User Interface (Frontend)
- **Files:** `frontend/src/` (React + TypeScript + Vite)
- **What it does:**
  - Modern, responsive chat interface with drag-and-drop PDF upload and live processing status.
  - Shows an interactive **CRAG Badge** indicating whether evidence was classified as Correct, Ambiguous, or Corrected.
  - Displays a clickable **Evidence Drawer** showing the exact source text chunks and visual page crops.
  - Includes a real-time **Latency Waterfall** breaking down time spent across Dense Search, ColPali, RRF, CRAG Evaluation, and LLM Generation.

---

## 4. Complete Technology Stack

| Layer | Technology | Version | Purpose in AMCRAG | Why Selected |
| :--- | :--- | :--- | :--- | :--- |
| **Language** | Python | `>=3.11` | Core backend, pipeline & ML orchestration | Native ecosystem for PyTorch, Hugging Face, and async services |
| **API Framework** | FastAPI | `>=0.110.0` | High-throughput REST & async SSE streaming | Native Pydantic integration, async streaming, OpenAPI documentation |
| **Server Engine** | Uvicorn | `>=0.27.0` | ASGI production web server | Fast event loop handling non-blocking streaming connections |
| **Vector Database** | Qdrant | `>=1.9.0` | Dense vector & ColPali multi-vector storage | Supports high-dim cosine vectors and native multi-vector operations |
| **Lexical Engine** | rank-bm25 | `>=0.2.2` | In-memory BM25Okapi sparse retrieval | Instant lexical search with zero external database overhead |
| **PDF Processing** | PyMuPDF (fitz) | `>=1.24.0` | Rapid PDF parsing & high-DPI page rendering | Blazing fast C++ rendering engine (~10-50ms per page) |
| **Layout Extraction** | IBM Docling | `>=2.0.0` | Deep document layout, table, and hierarchy parsing | High-precision table extraction preserving column/row relationships |
| **Deep Learning** | PyTorch | `>=2.1.0` | Neural network tensor execution | Industry standard for Hugging Face and vision-language models |
| **Transformer Hub** | Transformers | `>=4.40.0` | Model loading and tokenization | Unified API for BGE, RoBERTa, and T5 architectures |
| **Sentence Models** | Sentence-Transformers | `>=2.2.2` | Bi-encoder embeddings and cross-encoders | Pre-built pooling, cosine distance, and normalized embeddings |
| **Vision Model SDK** | ColPali Engine | `>=0.3.0` | PaliGemma multi-vector visual retrieval | Native implementation of late-interaction MaxSim scoring |
| **Image Processing** | Pillow (PIL) | `>=10.0.0` | Image conversion, resizing, and color mode handling | Fast RGBA to RGB conversion for model forward passes |
| **LLM Provider 1** | Ollama SDK | `>=0.4.0` | Connection to Ollama Cloud & local models | Clean async client for open-weights models (`gemma4:31b`) |
| **LLM Provider 2** | Google GenAI SDK | `>=0.1.0` | Multimodal answer generation via Gemini | Direct PIL image support with massive 1M token context window |
| **Validation** | Pydantic v2 | `>=2.0.0` | Data contracts, schema validation, and config | Strict runtime type-checking with high-speed Rust core |
| **Settings** | Pydantic-Settings | `>=2.0.0` | Environment variable parsing from `.env` | Safe handling of API keys, model names, and system paths |
| **Testing** | PyTest | `>=8.0.0` | Automated test suite execution | Full coverage across unit, integration, and benchmark tests |
| **Frontend Core** | React + Vite | `^18.3` | User interface and document management app | Instant Hot Module Replacement (HMR) and lightweight footprint |
| **Frontend Language**| TypeScript | `^5.5` | Type-safe client development | Matches backend Pydantic API response contracts |

---

## 5. Machine Learning & Foundation Models Used

AMCRAG integrates 5 distinct AI models, each specialized for a specific phase of the pipeline:

```
┌────────────────────────────────────────────────────────────────────────┐
│                        AMCRAG MODEL MATRIX                             │
├──────────────────────┬────────────────────────┬───────────┬────────────┤
│ Pipeline Stage       │ Model Checkpoint       │ Size      │ VRAM / RAM │
├──────────────────────┼────────────────────────┼───────────┼────────────┤
│ 1. Dense Text Search │ BAAI/bge-base-en-v1.5  │ 109M      │ ~1.0 GB    │
│ 2. Visual Page Search│ vidore/colpali-v1.2    │ 3.0B      │ ~6.0 GB    │
│ 3. Cross Reranker    │ BAAI/bge-reranker-base │ 278M      │ ~1.5 GB    │
│ 4. CRAG Quality Gate │ Mindie/CRAG-Evaluator  │ 770M      │ ~3.5 GB    │
│ 5. Answer Generation │ gemma4:31b (Ollama)    │ 31B       │ Cloud/API  │
│    (or Multimodal)   │ gemini-1.5-flash       │ API       │ Cloud/API  │
└──────────────────────┴────────────────────────┴───────────┴────────────┘
```

### Detailed Model Specifications:

#### 1. Dense Semantic Text Embedding Model
- **Model Checkpoint:** `BAAI/bge-base-en-v1.5`
- **Architecture:** BERT-base (Bidirectional Encoder Representations from Transformers)
- **Parameters:** 109 Million (~438 MB weights)
- **Embedding Dimension:** 768 dimensions (L2-normalized)
- **Max Tokens:** 512 tokens
- **Role:** Converts text chunks into mathematical vectors where concepts with similar meanings sit close together in vector space.

#### 2. Multimodal Vision-Language Model (ColPali)
- **Model Checkpoint:** `vidore/colpali-v1.2` (LoRA adapter) + `vidore/colpaligemma-3b-pt-448-base` (weights)
- **Foundation Architecture:** Google PaliGemma-3B (SigLIP vision encoder + Gemma-2B language model)
- **Parameters:** ~3.0 Billion (~6.1 GB weights)
- **Patch Dimension:** 128 dimensions per patch vector (~1024 patch vectors per page)
- **Role:** Understands the visual layout of PDF pages. It identifies bar charts, scatter plots, financial tables, and figures without needing error-prone OCR.

#### 3. Joint Cross-Encoder Candidate Reranker
- **Model Checkpoint:** `BAAI/bge-reranker-base`
- **Architecture:** RoBERTa / XLM-RoBERTa Cross-Encoder
- **Parameters:** 278 Million (~1.1 GB weights)
- **Input:** Pair `(query, passage_text)`
- **Role:** Unlike bi-encoders that encode query and passage separately, the cross-encoder feeds both into full cross-attention simultaneously, computing an ultra-accurate relevance score.

#### 4. Corrective RAG (CRAG) Evaluator Gate
- **Model Checkpoint:** `Mindie/CRAG-Evaluator` (upstream: `HuskyInSalt/CRAG`)
- **Base Architecture:** Google T5-Large (Text-to-Text Transfer Transformer)
- **Parameters:** ~770 Million (~3.1 GB weights)
- **Input Format:** `{query} [SEP] {candidate_content}`
- **Role:** Operates as an intelligent quality checkpoint. Scores whether candidate evidence actually answers the user's question, triggering retries when evidence is weak.

#### 5. Generation Large Language Models (LLMs)
- **Default Production Model:** `gemma4:31b` via Ollama Cloud (`https://ollama.com`)
  - **Parameters:** 31 Billion parameters
  - **Role:** Synthesizes final, professional prose citing source tags (`[E1]`, `[E2]`).
- **Multimodal Alternative:** `gemini-1.5-flash` via Google GenAI SDK
  - **Context Window:** 1,000,000 tokens
  - **Role:** Direct inspection of visual PNG page crops alongside text blocks.

---

## 6. Mathematical Formulas Explained Simply

AMCRAG uses 6 key mathematical formulas. Here is what each one means, why it is used, and how it works:

---

### Formula 1: Cosine Similarity (Dense Semantic Search)

#### The Formula:
$$\text{CosineSim}(\mathbf{q}, \mathbf{d}) = \frac{\mathbf{q} \cdot \mathbf{d}}{\|\mathbf{q}\|_2 \|\mathbf{d}\|_2} = \frac{\sum_{i=1}^{D} q_i d_i}{\sqrt{\sum_{i=1}^{D} q_i^2} \sqrt{\sum_{i=1}^{D} d_i^2}}$$

When vectors are already L2-normalized ($\|\mathbf{q}\|_2 = 1$ and $\|\mathbf{d}\|_2 = 1$), this simplifies to a fast dot product:
$$\text{CosineSim}(\mathbf{q}, \mathbf{d}) = \sum_{i=1}^{D} q_i d_i$$

#### What it means in plain English:
Imagine two arrows pointing from the center of a circle. Cosine similarity measures the **angle** between the two arrows, ignoring how long they are:
- If the arrows point in the exact same direction (angle = $0^\circ$), $\cos(0) = 1.0$ (identical meaning).
- If the arrows are perpendicular (angle = $90^\circ$), $\cos(90) = 0.0$ (completely unrelated).
- If they point in opposite directions, $\cos(180) = -1.0$.

#### Why AMCRAG uses it:
It allows Qdrant to find passages that have the **same meaning** as the query, even if they use completely different vocabulary.

---

### Formula 2: BM25Okapi (Sparse Lexical Search)

#### The Formula:
$$\text{Score}_{\text{BM25}}(D, Q) = \sum_{t \in Q} \text{IDF}(t) \cdot \frac{f(t, D) \cdot (k_1 + 1)}{f(t, D) + k_1 \cdot \left(1 - b + b \cdot \frac{|D|}{\text{avgdl}}\right)}$$

Where Inverse Document Frequency ($\text{IDF}$) is calculated as:
$$\text{IDF}(t) = \ln\left(\frac{N - n(t) + 0.5}{n(t) + 0.5} + 1\right)$$

#### Variables Explained:
- $Q$: The search query; $t$: An individual word in the query.
- $f(t, D)$: How many times word $t$ appears in document chunk $D$.
- $|D|$: Length of chunk $D$ in words; $\text{avgdl}$: Average length of all chunks.
- $N$: Total number of chunks in the system; $n(t)$: Number of chunks that contain word $t$.
- $k_1 = 1.5$: Controls term saturation (prevents repeating a word 50 times from giving 50x score).
- $b = 0.75$: Controls document length penalization (long, rambling documents get normalized).

#### What it means in plain English:
1. **Rare words matter more:** If you search *"ELSS tax deduction under Section 80C"*, the word *"80C"* is rare and gets huge weight, while *"under"* is common and gets almost zero weight.
2. **Diminishing returns:** Mentioning a keyword once helps a lot. Mentioning it 20 times helps only slightly more.
3. **Length fairness:** A short chunk focused entirely on your keyword gets a higher score than a 10-page chapter that mentions it once in passing.

---

### Formula 3: Reciprocal Rank Fusion (RRF)

#### The Formula:
$$\text{RRF}(d) = \sum_{m \in M} w_m \cdot \frac{1}{k + \text{rank}_m(d)}$$

In AMCRAG:
$$\text{RRF}(d) = w_{\text{dense}} \cdot \frac{1}{60 + \text{rank}_{\text{dense}}(d)} + w_{\text{sparse}} \cdot \frac{1}{60 + \text{rank}_{\text{sparse}}(d)} + w_{\text{visual}} \cdot \frac{1}{60 + \text{rank}_{\text{visual}}(d)}$$

#### Variables Explained:
- $d$: A candidate document chunk or visual page.
- $M$: Set of retrieval modalities ($\text{dense}, \text{sparse}, \text{visual}$).
- $\text{rank}_m(d)$: The position of document $d$ in the result list of modality $m$ ($1$ for 1st place, $2$ for 2nd place, etc.). If not found in that modality, its term is $0$.
- $k = 60$: The canonical smoothing constant established by Cormack, Clarke, and Büttcher.
- $w_m = 1.0$: Modality importance weights (configurable in `.env`).

#### What it means in plain English:
Different search engines output completely different score scales. Dense search gives cosine scores between $0.0$ and $1.0$, while BM25 gives scores like $14.8$ or $3.2$. You cannot just add those numbers together!

RRF solves this by **throwing away raw scores and only looking at rankings**:
- If a document is #1 in Dense Search, its score is $\frac{1}{60 + 1} = \frac{1}{61} \approx 0.01639$.
- If that same document is also #2 in BM25, it gains an additional $\frac{1}{60 + 2} = \frac{1}{62} \approx 0.01613$.
- Total fused score = $0.01639 + 0.01613 = 0.03252$.

A document that performs well across **multiple** search methods will always beat a document that only scored high in one method.

---

### Formula 4: ColPali Late-Interaction MaxSim Scoring

#### The Formula:
Given a query $Q$ with $N$ token vectors and a PDF page $P$ with $M$ image patch vectors:
$$\mathbf{E}_Q = \{\mathbf{q}_1, \mathbf{q}_2, \dots, \mathbf{q}_N\} \quad (\mathbf{q}_i \in \mathbb{R}^{128})$$
$$\mathbf{E}_P = \{\mathbf{p}_1, \mathbf{p}_2, \dots, \mathbf{p}_M\} \quad (\mathbf{p}_j \in \mathbb{R}^{128})$$

The MaxSim similarity score is:
$$\text{Score}_{\text{MaxSim}}(Q, P) = \frac{1}{N} \sum_{i=1}^{N} \max_{j=1}^{M} \left( \frac{\mathbf{q}_i \cdot \mathbf{p}_j}{\|\mathbf{q}_i\|_2 \|\mathbf{p}_j\|_2} \right)$$

#### What it means in plain English:
Standard models squash an entire page image into a single vector. That loses all fine details like small chart numbers or table cells.

ColPali does something brilliant:
1. It cuts the page image into ~1024 small square patches and creates a vector for **every single patch**.
2. For every word in your question, it scans all 1024 patches on the page and finds the **single patch that matches that word best** ($\max$).
3. It takes the average of those best matches across all words in your question ($\frac{1}{N} \sum$).

If your question asks *"What does the blue bar show?"*, the word *"blue bar"* will lock onto the exact visual patch where the blue bar is drawn, giving the page a top score.

---

### Formula 5: Score Normalization for Joint Reranking (Min-Max Scaling)

#### The Formula:
When operating in `"full_blend"` mode, raw reranker or retrieval scores are normalized to a uniform $[0.0, 1.0]$ interval:
$$\hat{S}(d) = \frac{S(d) - S_{\min}}{S_{\max} - S_{\min} + \epsilon}$$

Where $\epsilon = 10^{-6}$ prevents division by zero if all scores are identical.

#### What it means in plain English:
If one search engine gives scores from $20$ to $100$, and another gives scores from $0.1$ to $0.9$, Min-Max scaling stretches and squeezes both scales so they both fit perfectly between $0$ (worst candidate) and $1$ (best candidate).

---

### Formula 6: CRAG Evidence Quality Scoring & Dynamic Thresholds

#### The Formula:
The CRAG decision engine categorizes evidence quality using two calibrated thresholds:
- Upper Threshold: $\delta_{\text{upper}} = 0.65$
- Lower Threshold: $\delta_{\text{lower}} = 0.30$

$$\text{Decision}(S) = \begin{cases} 
\mathbf{CORRECT} & \text{if } S \ge \delta_{\text{upper}} \ (0.65) \\ 
\mathbf{AMBIGUOUS} & \text{if } \delta_{\text{lower}} \le S < \delta_{\text{upper}} \ (0.30 \le S < 0.65) \\ 
\mathbf{INCORRECT} & \text{if } S < \delta_{\text{lower}} \ (0.30) 
\end{cases}$$

For composite confidence across $K$ candidates:
$$S_{\text{composite}} = \gamma \cdot \max_{k=1}^K S_k + (1 - \gamma) \cdot \frac{1}{K} \sum_{k=1}^K S_k$$
where $\gamma = 0.70$ gives primary weight to the single best candidate while still considering overall pool quality.

#### What it means in plain English:
Instead of blindly assuming that retrieved documents are useful, CRAG acts as a bouncer:
- If confidence is **$65\%$ or higher**, the evidence is verified $\to$ send to LLM.
- If confidence is **between $30\%$ and $65\%$**, it's borderline $\to$ try to clarify or re-check.
- If confidence is **below $30\%$**, the search failed $\to$ rewrite the question and search again.
- If it still fails after 2 attempts, **refuse to answer** to guarantee zero hallucination.

---

## 7. Key Architectural Design Decisions & Trade-Offs

### Decision 1: Hybrid Retrieval (Dense + Sparse) vs. Dense-Only
- **Decision:** Combine BGE vector search with BM25 Okapi lexical search.
- **Why:** Dense embeddings are great at semantic understanding, but notoriously weak at matching exact strings like product codes (`XR-700`), financial regulations (`Section 80C`), or proper names. BM25 provides guaranteed precision for exact terms, while BGE provides conceptual understanding.

### Decision 2: ColPali Visual Retrieval vs. Traditional OCR
- **Decision:** Use vision-language patch embeddings (ColPali) instead of extracting images to text via OCR.
- **Why:** OCR flattens documents into plain unstructured text strings. In that process, table column alignments, graph curves, flowchart arrows, and visual hierarchies are permanently destroyed. ColPali reads the page image as a human does, preserving spatial context.

### Decision 3: Late-Interaction (MaxSim) vs. Single-Vector Embeddings
- **Decision:** Store ~1024 vectors per page instead of 1 vector per page.
- **Why:** A single 768-dim vector cannot represent 1,000 words, 3 charts, and a table simultaneously without losing detail. Late-interaction preserves fine-grained token-to-patch resolution.

### Decision 4: Cross-Encoder Reranking After RRF Fusion
- **Decision:** Pass the top fused candidates through `bge-reranker-base`.
- **Why:** Bi-encoders compress query and document independently. A cross-encoder feeds both into full cross-attention simultaneously, catching subtle nuances that bi-encoders miss.

### Decision 5: The CRAG Quality Gate (Corrective Loop)
- **Decision:** Insert a T5-Large evaluator before the answer generation LLM.
- **Why:** The single biggest cause of AI hallucination is feeding the model irrelevant or misleading context. If the retrieval is bad, generating an answer is guaranteed to fail. CRAG stops the pipeline and fixes the search first.

### Decision 6: Zero-Hallucination Safe Halt
- **Decision:** When evidence is evaluated as insufficient after retries, return an immediate refusal in $< 0.1\text{ ms}$ without calling the generation LLM.
- **Why:** Factual integrity is paramount in enterprise and legal document QA. It is vastly better for an AI to state *"There is insufficient evidence in the uploaded documents to answer this question"* than to invent plausible-sounding falsehoods.

### Decision 7: Multi-Provider LLM Abstraction with Streaming Support
- **Decision:** Build an extensible `AnswerGenerator` supporting Ollama Cloud (`gemma4:31b`), Google Gemini (`gemini-1.5-flash`), OpenAI, and an offline mock.
- **Why:** Gives the system complete deployment flexibility: fully local/private via Ollama, low-latency cloud via Gemini, and 100% reliable air-gapped unit testing via the mock.

---

## 8. End-to-End Walkthrough: Life of a Query

To see all these pieces working together, follow what happens when a user types:
> *"What was the operating profit margin in 2024 according to the financial report?"*

```
Step 1: Ingestion (Preprocessing phase)
   • Financial report PDF is uploaded.
   • PyMuPDF renders page 12 as a 150 DPI PNG (data/page_images/fin_p12.png).
   • Text chunking extracts: "In 2024, operating profit reached $18.4M on $100M revenue..."
   • Chunks indexed in Qdrant (BGE 768-dim) and BM25 index. Page image indexed in ColPali.

Step 2: Retrieval Dispatch
   • Dense Search finds chunk with cosine score 0.88 (Rank #1).
   • Sparse Search finds exact tokens 'operating', 'profit', 'margin', '2024' (Rank #1).
   • ColPali finds Page 12 visual chart with MaxSim score 24.6 (Rank #1).

Step 3: RRF Fusion & Reranking
   • RRF combines all three streams:
     Score = 1/(60+1) + 1/(60+1) + 1/(60+1) = 0.04918 (Clear winner).
   • BGE Cross-Encoder reranks the passage, assigning confidence 0.94.

Step 4: CRAG Quality Gate
   • T5-Large Evaluator reads:
     "What was the operating profit margin in 2024? [SEP] In 2024, operating profit reached $18.4M..."
   • Evaluator outputs score: 0.92 >= 0.65 -> Label: CORRECT.
   • Refinement extracts relevant sentence strips.

Step 5: Context Assembly
   • ContextBuilder formats evidence:
     [E1] Source: financials_2024.pdf, Page 12 | Type: text
     In 2024, the company recorded an operating profit margin of 18.4%, up 210 bps.

Step 6: LLM Generation & Citation
   • Dispatched to Ollama Cloud (gemma4:31b) with strict grounding instructions.
   • Streamed response tokens to frontend via Server-Sent Events (SSE):
     "According to the 2024 financial report, the operating profit margin was 18.4% [E1]."
   • User sees grounded response, clickable [E1] citation badge, and latency breakdown.
```

---

## 9. Summary & Verification

AMCRAG is an end-to-end engineered system that bridges the gap between text search, computer vision, and language models:
- **Fast:** Parallel asynchronous search channels with sub-second retrieval.
- **Accurate:** Fuses dense semantic intuition with sparse exact matching and late-interaction visual understanding.
- **Safe:** Guarded by CRAG evidence evaluation and zero-hallucination safe halts.
- **Explainable:** Every single factual claim links back to a bracketed evidence source (`[E1]`) and visual document page.
