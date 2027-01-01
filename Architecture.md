# AMCRAG: Adaptive Multimodal Corrective Retrieval-Augmented Generation
## System Architecture, Technical Design & Engineering Guide

> **Project Name:** AMCRAG (AMC-RAG)  
> **Core Purpose:** Answering questions about uploaded documents that contain text, tables, figures, charts, and diagrams.  
> **Guiding Philosophy:** Search in more than one way, check the evidence before answering, search again if it is weak, and show the source of every answer.  
> **Last updated:** 1 January 2027

---

## 1. Project at a Glance (In Simple Words)

Most traditional RAG (Retrieval-Augmented Generation) systems work like a student who only reads the text of a textbook while ignoring all the pictures, charts, and diagrams. If an exam question asks about a bar chart, that student fails. If such a system finds irrelevant text, it also passes that text to the AI anyway, which can make the AI invent an answer (**hallucinate**).

**AMCRAG works like a team of experts:**
1. **The Scanner (Ingestion):** Turns every upload into pages, extracts the text, and takes a picture of each page.
2. **The Eyes (Image Reading):** Reads the words in scans and figures with OCR, and describes what charts and diagrams show with a vision model.
3. **The Detective (Hybrid Search):** Finds passages by meaning and by exact keywords.
4. **The Judge (CRAG):** Scores the passages before anything is answered.
   - **Correct:** go on to the answer.
   - **Ambiguous:** reword the query and search once more, then go on with the best passages.
   - **Incorrect:** reword the query and search again, up to two more times. If nothing fits, say so instead of answering.
5. **The Author (Answer Generation):** Writes an answer with numbered citations such as `[1]`. If the question is about a figure, the vision model looks at the figure itself.

### What is connected today

The repository holds more parts than the web app uses. This table shows which is which.

| Part | Web app | Notes |
| :--- | :---: | :--- |
| PyMuPDF extraction, chunking, page images | Yes | Docling is used instead if it is installed |
| RapidOCR and the Qwen vision model (`qwen2.5vl:3b`) | Yes | The vision model is optional. Replaces ColPali, see Decision 2 |
| BGE + BM25 search with RRF fusion | Yes | |
| CRAG with the rule-based evaluator | Yes | |
| Answers from Ollama (`llama3.2`) | Yes | Any other Ollama model can be set |
| BGE reranker (`BAAI/bge-reranker-base`) | **Off** | Built and tested. Made the ranking worse, see Decision 8 |
| T5 CRAG evaluator | **Off** | Built and tested. No better than guessing, see Decision 4 |
| Cross-encoder (MiniLM) CRAG evaluator | **No** | Available in `app/crag/evaluator.py`, with no setting to switch it on |

---

## 2. High-Level System Architecture

This is the data flow of the web app, from upload to answer:

```mermaid
flowchart TD
    subgraph Ingestion ["1. Upload and Indexing (background thread)"]
        Upload["Upload: PDF, Word, Markdown, HTML, text, PNG, JPG"]
        Convert["Convert to PDF pages (document_converter)"]
        Extract["Text Extraction (PyMuPDF, or Docling if installed)"]
        Render["Page Images (150 DPI PNG)"]
        Images["Image Reading: RapidOCR + qwen2.5vl:3b"]
        Chunks["Chunks (800 characters, 150 overlap)"]
        Dense["BGE Index (local Qdrant, 768-dim)"]
        Sparse["BM25 Index (in memory)"]

        Upload --> Convert --> Extract
        Extract --> Render
        Extract --> Images
        Extract --> Chunks
        Images -->|"Words and descriptions"| Chunks
        Chunks --> Dense
        Chunks --> Sparse
    end

    subgraph Search ["2. Search"]
        Question["Question"]
        Kind{"Asks for a summary of a document?"}
        DenseSearch["Dense Search (top 25)"]
        SparseSearch["BM25 Search (top 25)"]
        RRF["Reciprocal Rank Fusion (k=60, top 10)"]
        Sample["Up to 12 passages spread through the document"]

        Question --> Kind
        Kind -->|"No"| DenseSearch --> RRF
        Kind -->|"No"| SparseSearch --> RRF
        Kind -->|"Yes"| Sample
    end

    Dense -.-> DenseSearch
    Sparse -.-> SparseSearch

    subgraph Gate ["3. CRAG Quality Gate"]
        Score["Score each passage: half cosine similarity, half word overlap"]
        Verdict{"Best score"}
        Reword["Reword the query"]
        Keep["Keep up to 6 passages within 80% of the best"]

        RRF --> Score --> Verdict
        Verdict -->|"0.65 or more: CORRECT"| Keep
        Verdict -->|"Between: AMBIGUOUS, first time"| Reword
        Verdict -->|"Between: AMBIGUOUS, after a retry"| Keep
        Verdict -->|"0.30 or less: INCORRECT, retries left"| Reword
        Reword --> DenseSearch
        Reword --> SparseSearch
    end

    subgraph Answering ["4. Answer"]
        Figure{"Is one of the top 2 passages a figure?"}
        Vision["Vision model looks at the figure (qwen2.5vl:3b)"]
        Text["Text model reads the passages (llama3.2)"]
        Refuse["Say nothing was found (no model is called)"]
        Response["Answer with numbered citations and page images"]

        Keep --> Figure
        Figure -->|"Yes"| Vision --> Response
        Figure -->|"No"| Text --> Response
        Vision -.->|"Unavailable or empty"| Text
        Verdict -->|"INCORRECT, no retries left"| Refuse --> Response
        Sample --> Text
    end
```

The diagram shows the default settings. With the optional reranker on, search returns 20 passages instead of 10, and the reranker picks the 6 that CRAG checks. With T5 on, T5 scores up to 6 passages instead of the formula.

One exception is not in the diagram: if no passage is accepted but the question uses a word such as *chart*, *bar*, or *diagram*, the best-ranked figure is shown to the vision model anyway. Questions like *"Which bar is the longest?"* often share no words with the chart they are about.

---

## 3. Subsystem Breakdown (Module by Module)

### Module 1: Document Processing & Ingestion (Person 1)
- **Files:** `app/extractors/`, `app/chunking/text_chunker.py`, `app/services/pipeline.py`, `app/services/page_renderer.py`, `app/services/duplicate_detector.py`
- **What it does:**
  - Extracts text with **IBM Docling** if it is installed, and with **PyMuPDF** otherwise or if Docling fails. Docling is not in the default installation.
  - Flags a page as scanned when it has fewer than 40 characters of text (`ocr_min_chars_per_page`) and either contains an image or has no text at all.
  - Renders every page as a 150 DPI PNG, which the web app shows next to an answer.
  - Splits text into chunks of up to 800 characters with up to 150 characters of overlap, without cutting sentences where possible.
- On the command line (`python app/cli.py --file <pdf>`) it takes PDFs only and does not read images.

### Module 2: Hybrid Text Retrieval (Person 2)
- **Files:** `app/retrieval/dense_engine.py`, `app/retrieval/sparse_engine.py`, `app/retrieval/fusion_engine.py`, `app/retrieval/hybrid_retriever.py`, `app/retrieval/reranker.py`
- **What it does:**
  - **Dense engine:** encodes chunks into 768-dimensional vectors with `BAAI/bge-base-en-v1.5` and stores them in the **Qdrant** collection `amc_rag_text_chunks`. The web app uses Qdrant's local mode, so no Qdrant server is needed.
  - **Sparse engine:** keeps a **BM25Okapi** index in memory. The web app rebuilds it from the stored chunks each time it starts.
  - **Fusion:** merges both rankings with Reciprocal Rank Fusion.
  - **Reranker (off by default):** reads the question and each passage together and reorders the results. Switch it on by setting `AMCRAG_RERANKER_MODEL` to a Hugging Face name or a folder. If the model can't be loaded, the search order is kept.
  - Why both searches? Dense search understands synonyms (e.g. *"cardiovascular disorder"* $\to$ *"heart attack"*), while sparse search catches exact serial numbers, acronyms, and product codes (e.g. *"Form 10-K Section 404"*).

### Module 3: Image Reading with Qwen (Person 3)
- **Files:** `app/services/image_reader.py`
- **What it does**, for every upload in the web app:
  - **Finds figures:** stored images, and charts drawn with lines and shapes. Icons, logos, and images repeated on three or more pages are skipped.
  - **Reads the words** in scanned pages and figures with **RapidOCR**, on the CPU.
  - **Describes figures** with `qwen2.5vl:3b` in Ollama, up to 40 images per document. It first asks whether the figure has arrows, because diagrams need a different prompt.
  - Stores the words and descriptions as normal chunks marked `from_image`, with the figure's position on the page, so the figure can be found and opened again later.
- Without the vision model, only the words are read, and the document shows a warning.

### Module 4: Corrective RAG Quality Gate (Person 4)
- **Files:** `app/crag/evaluator.py`, `app/crag/decisions.py`, `app/crag/correction.py`, `app/crag/controller.py`
- **What it does:**
  - Scores each passage against the question. The web app uses `HeuristicCRAGEvaluator`, which averages cosine similarity and word overlap and needs no model of its own.
  - Turns the best score into a verdict:
    1. **`CORRECT` ($\ge 0.65$):** go on to the answer.
    2. **`AMBIGUOUS` (between $0.30$ and $0.65$):** search once more, then go on.
    3. **`INCORRECT` ($\le 0.30$):** search again, up to two more times, then stop.
  - Rewords the query for each new search, and never repeats one it has already tried.
- **Other evaluators:** set `AMCRAG_CRAG_EVALUATOR=t5` to use `T5CRAGEvaluator`, with the model from `AMCRAG_CRAG_T5_MODEL` (`Mindie/CRAG-Evaluator` by default). `CrossEncoderCRAGEvaluator` (`cross-encoder/ms-marco-MiniLM-L-6-v2`) has no setting and can only be used from code. Both fall back to the rule-based one if their model can't be loaded.

### Module 5: Web App Backend (Person 5)
- **Files:** `app/api/`, `app/services/knowledge_base.py`, `app/services/document_converter.py`, `app/services/orchestrator.py`, `app/services/generator.py`
- **What it does:**
  - **Conversion** (`document_converter.py`): turns Word, Markdown, HTML, text, and picture files into PDF pages, so every format has page numbers and page images to cite.
  - **Library** (`knowledge_base.py`): stores uploads, processes them one at a time in the background, and searches them. An upload that was interrupted continues at the next start. Uploading the same file twice keeps one copy.
  - **Question workflow** (`orchestrator.py`): decides between a search and a document summary, runs search and CRAG, and picks the passages.
  - **Answers** (`generator.py`): sends the passages to Ollama. If no model is available, the app shows the best passages without a written answer.
- Each question is answered on its own. Earlier questions and answers are not sent to the model.

| Endpoint | Purpose |
| :--- | :--- |
| `GET /api/health` | Whether search and the answer model are ready |
| `GET /api/documents` | List uploaded documents and their progress |
| `POST /api/documents` | Upload a file (up to 50 MB) |
| `GET /api/documents/{id}` | One document's status |
| `DELETE /api/documents/{id}` | Remove a document |
| `GET /api/documents/{id}/pages/{page}` | Page image |
| `POST /api/query` | Answer as one JSON response. `document_ids` limits the search to chosen files |
| `POST /api/query/stream` | Answer as server-sent events (SSE): `evidence`, then `token`, then `done` |

There is no login. The server accepts connections only from the same computer unless it is started with `--host 0.0.0.0`.

### Module 6: Web User Interface (Person 5)
- **Files:** `frontend/src/` (React + TypeScript + Vite), served by the backend from `frontend/dist/`
- **What it does:**
  - Takes files by pasting, dropping them anywhere on the page, or the **+** button. Pasted screenshots are named by the time they were pasted. Text copied from Word or Excel is pasted as text, even though those programs also copy a picture of it.
  - Shows added files inside the question box, with their progress. Questions are about those files, or about all files if there are none in the box.
  - A question can be sent while its files are still being read. It waits, then answers.
  - Shows text answers as they are written, and has a Stop button. Answers about a figure appear all at once.
  - Keeps the last 30 chats in the browser (`localStorage`), not on the server. Files are on the server and are shared by everyone who can open the app.
  - Works on phones, and follows the light or dark setting of the device.
  - Lists the cited sources under each answer. Opening one shows the passage and its page image, and says when the text came from an image.
  - **How this was answered** shows the CRAG verdict, the queries that were tried, and the time spent searching and writing.

### Where data is stored
The web app keeps everything in `data/library/` (`AMCRAG_LIBRARY_DIR`): uploads, extracted chunks, page images, the Qdrant index, and `library.json`, which lists the documents. Ollama keeps its models in its own folder.

---

## 4. Complete Technology Stack

| Layer | Technology | Version | Purpose in AMCRAG |
| :--- | :--- | :--- | :--- |
| **Language** | Python | `3.11` | Backend, pipeline, and models |
| **API Framework** | FastAPI | `>=0.110.0` | REST API and answer streaming |
| **Server** | Uvicorn | `>=0.29.0` | Runs the web app |
| **Vector Database** | Qdrant client | `>=1.9.0` | Stores vectors, in local mode or on a server |
| **Lexical Engine** | rank-bm25 | `>=0.2.2` | In-memory BM25Okapi search |
| **PDF Processing** | PyMuPDF | `>=1.24.0` | Text extraction, page images, and converting other formats to PDF |
| **Word Files** | python-docx | `>=1.1.0` | Reads `.docx` uploads |
| **OCR** | RapidOCR + ONNX Runtime | `>=3.0.0` / `>=1.17.0` | Reads words in images, on the CPU |
| **Embeddings** | Sentence-Transformers + PyTorch | `>=2.2.2` / `>=2.0.0` | Runs the BGE model |
| **Local Models** | Ollama, called with httpx | `>=0.27.0` (httpx) | Runs the answer model and the vision model |
| **Validation & Settings** | Pydantic + Pydantic-Settings | `>=2.0.0` | Data contracts, and settings from `.env` |
| **Testing** | PyTest | `>=8.0.0` | Automated tests |
| **Frontend** | React | `^19.3` | User interface |
| **Frontend Build** | Vite + TypeScript | `^8.4` / `^7.1` | Build and type checking |
| *Optional* | IBM Docling | `>=2.0.0` | Layout and table extraction |

---

## 5. Machine Learning Models Used

### Used by the web app

| Stage | Model | Parameters | Where it runs |
| :--- | :--- | :--- | :--- |
| Dense text search | `BAAI/bge-base-en-v1.5` | 109M | In the app, on the GPU if PyTorch can use one, otherwise on the CPU |
| Words in images | RapidOCR's default models (PP-OCR) | Small | In the app, on the CPU |
| Figure descriptions and figure questions | `qwen2.5vl:3b` | 3.8B, 3.2 GB download | Ollama |
| Text answers | `llama3.2` | 3.2B, 2.0 GB download | Ollama |

#### 1. Dense text embeddings: `BAAI/bge-base-en-v1.5`
- **Architecture:** BERT-base, about 438 MB of weights
- **Output:** 768 dimensions, L2-normalized; reads up to 512 tokens
- **Role:** places passages with similar meanings close together, so they can be found without matching words.

#### 2. Vision model: `qwen2.5vl:3b`
- **Role:** describes figures when a document is uploaded, and looks at the figure again when a question is about it.
- **Memory:** about 5 GB of graphics memory and 6 GB of system memory while in use.
- **Setting:** `AMCRAG_VISION_MODEL`. Leave it empty to only read the words in images.

#### 3. Answer model: `llama3.2`
- **Role:** writes answers from the numbered passages it is given, at low temperature.
- **Setting:** `AMCRAG_LLM_MODEL` and `AMCRAG_LLM_URL`. For a larger model, use another one in Ollama, or Ollama Cloud with `AMCRAG_LLM_API_KEY`.

### Available in the code, off by default

| Model | Parameters | Role |
| :--- | :--- | :--- |
| `BAAI/bge-reranker-base` | 278M, ~1.1 GB | Reranker |
| `Mindie/CRAG-Evaluator` (T5-Large) | ~770M, ~3.1 GB | CRAG evaluator |
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | Small | CRAG evaluator, or reranker |

---

## 6. Mathematical Formulas Explained Simply

All four are used for every question the web app searches for.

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
$$\text{IDF}(t) = \ln\left(\frac{N - n(t) + 0.5}{n(t) + 0.5}\right)$$

For words found in more than half of the chunks this would be negative, so `rank-bm25` uses a small value instead: a quarter of the average IDF.

#### Variables Explained:
- $Q$: The search query; $t$: An individual word in the query.
- $f(t, D)$: How many times word $t$ appears in document chunk $D$.
- $|D|$: Length of chunk $D$ in words; $\text{avgdl}$: Average length of all chunks.
- $N$: Total number of chunks in the system; $n(t)$: Number of chunks that contain word $t$.
- $k_1 = 1.5$: Controls term saturation (prevents repeating a word 50 times from giving 50x score).
- $b = 0.75$: Controls document length penalization (long, rambling documents get normalized).

#### What it means in plain English:
1. **Rare words matter more:** If you search *"ELSS tax deduction under Section 80C"*, the word *"80C"* is rare and gets huge weight, while *"under"* is common and gets very little weight.
2. **Diminishing returns:** Mentioning a keyword once helps a lot. Mentioning it 20 times helps only slightly more.
3. **Length fairness:** A short chunk focused entirely on your keyword gets a higher score than a 10-page chapter that mentions it once in passing.

---

### Formula 3: Reciprocal Rank Fusion (RRF)

#### The Formula:
$$\text{RRF}(d) = \sum_{m \in M} w_m \cdot \frac{1}{k + \text{rank}_m(d)}$$

With all three channels:
$$\text{RRF}(d) = w_{\text{dense}} \cdot \frac{1}{60 + \text{rank}_{\text{dense}}(d)} + w_{\text{sparse}} \cdot \frac{1}{60 + \text{rank}_{\text{sparse}}(d)} + w_{\text{visual}} \cdot \frac{1}{60 + \text{rank}_{\text{visual}}(d)}$$

#### Variables Explained:
- $d$: A candidate document chunk or visual page.
- $M$: Set of retrieval modalities ($\text{dense}, \text{sparse}, \text{visual}$).
- $\text{rank}_m(d)$: The position of document $d$ in the result list of modality $m$ ($1$ for 1st place, $2$ for 2nd place, etc.). If not found in that modality, its term is $0$.
- $k = 60$: The canonical smoothing constant established by Cormack, Clarke, and Büttcher.
- $w_m = 1.0$: Modality importance weights.

The web app uses the dense and sparse channels only, so its visual term is always $0$.

#### What it means in plain English:
Different search engines output completely different score scales. Dense search gives cosine scores between $0.0$ and $1.0$, while BM25 gives scores like $14.8$ or $3.2$. You cannot just add those numbers together!

RRF solves this by **throwing away raw scores and only looking at rankings**:
- If a document is #1 in Dense Search, its score is $\frac{1}{60 + 1} = \frac{1}{61} \approx 0.01639$.
- If that same document is also #2 in BM25, it gains an additional $\frac{1}{60 + 2} = \frac{1}{62} \approx 0.01613$.
- Total fused score = $0.01639 + 0.01613 = 0.03252$.

With these settings, a passage found by **both** searches always ranks above a passage found by only one of them.

---

### Formula 4: CRAG Evidence Scoring & Thresholds

#### The Formula:
The rule-based evaluator scores each passage $d$ from two equal parts:
$$S(d) = 0.5 \cdot \text{CosineSim}(\mathbf{q}, \mathbf{d}) + 0.5 \cdot \frac{\text{question words found in } d}{\text{words in the question}}$$

If only keyword search found the passage, there is no cosine similarity and $0.5$ is used in its place.

The verdict depends on the best passage, $S_{\max} = \max_d S(d)$:
$$\text{Decision} = \begin{cases} 
\mathbf{CORRECT} & \text{if } S_{\max} \ge 0.65 \\ 
\mathbf{AMBIGUOUS} & \text{if } 0.30 < S_{\max} < 0.65 \\ 
\mathbf{INCORRECT} & \text{if } S_{\max} \le 0.30 
\end{cases}$$

The thresholds can be changed with `CRAG_UPPER_THRESHOLD` and `CRAG_LOWER_THRESHOLD`.

An overall confidence score is also recorded, from the best passage and the average of the top three ($K = 3$). It does not change the verdict:
$$S_{\text{overall}} = 0.7 \cdot S_{\max} + 0.3 \cdot \frac{1}{K} \sum_{k=1}^K S_k$$

#### What it means in plain English:
CRAG acts as a bouncer for evidence:
- **$65\%$ or higher:** good enough, go on to the answer.
- **Between $30\%$ and $65\%$:** reword the query and search once more. Then go on with the best passages, and the page tells the reader that they match only partly.
- **$30\%$ or lower:** reword and search again, up to two more times. If it still fails, no answer is written.

Passages from earlier searches are kept, so searching again can only add evidence. Of the accepted passages, only those scoring at least $80\%$ of the best one are used, and at most 6.

---

## 7. Key Architectural Design Decisions & Trade-Offs

### Decision 1: Hybrid Retrieval (Dense + Sparse) vs. Dense-Only
- **Decision:** Combine BGE vector search with BM25 keyword search.
- **Why:** Dense search understands meaning but is weak at exact strings such as product codes (`XR-700`), regulations (`Section 80C`), or names. BM25 is strong at exactly those.

### Decision 2: Qwen Instead of ColPali
- **Decision:** Use OCR and the Qwen vision model (`qwen2.5vl:3b`) for images. The project first planned to use ColPali, a model that searches page images directly. ColPali was removed from the code on 1 January 2027.
- **Why:** ColPali finds the right page but does not read or explain it, so a vision model is needed to answer anyway. ColPali also needs about 6 GB of graphics memory, which leaves no room for that vision model on a 6 GB card. Text from images now goes through the same search, CRAG check, and citations as all other text.
- **Trade-off:** A figure can only be found through its words and description. ColPali searches the page image itself, so it could use layout and visual detail that a description leaves out. The two approaches were not compared on the same questions.

### Decision 3: Look at the Figure Again vs. Answer From Its Description
- **Decision:** Use the stored description to find a figure, then send the image to the vision model with the question.
- **Why:** A general description leaves out most of the detail a question asks about. On the 22 practice charts, correct answers went from 7 of 40 with words only, to 16 with descriptions, to 23 in the final version, which looks at the figure.

### Decision 4: A Rule-Based CRAG Evaluator vs. T5-Large
- **Decision:** The web app scores evidence with a simple formula instead of the 3.1 GB T5 model.
- **Why:** It takes almost no time or memory, which matters on a laptop that also runs the answer and vision models. T5 was also tested, and could not tell answerable from unanswerable questions (section 9).
- **Trade-off:** It compares words and meaning but can't tell whether a passage actually answers the question. A passage on the right topic can pass without containing the answer.

### Decision 5: Say When There Is No Evidence
- **Decision:** If the evidence is still `INCORRECT` after the retries, show a fixed message without calling a model. In all other cases, the model is told to say so if the sources don't contain the answer.
- **Why:** A clear "not found" is more useful than a made-up answer. This lowers the risk of invented answers but does not remove it (see section 9).

### Decision 6: Ollama as the Only Model Provider
- **Decision:** Run the answer and vision models through Ollama, on the same computer by default.
- **Why:** Documents stay on the computer, there is no cost per question, and one API covers local models and Ollama Cloud. With Ollama Cloud, the passages and images used for an answer leave the computer.

### Decision 7: Convert Every Upload to PDF
- **Decision:** Lay out Word, Markdown, HTML, text, and picture files as PDF pages before processing.
- **Why:** There is one pipeline to maintain, and every source has a page that can be shown.

### Decision 8: No Reranker by Default
- **Decision:** The BGE reranker from the project plan is built, but switched off.
- **Why:** In tests it put the right passage first for 11 of 35 questions, compared with 27 without it. MiniLM ranked better (30 of 35), but complete answers did not improve and took about six times as long (section 9).
- **Trade-off:** Search sometimes ranks the right passage second or third. The model is given up to 6 passages, so it can still find the answer there.

---

## 8. End-to-End Walkthrough: Life of a Query

These examples are real runs of the app's code on 1 January 2027, with the default models.

### A. A question about text
Four short documents were uploaded: an annual report, a travel policy, a product guide, and an employee handbook. The question was:
> *"What was the operating margin in 2024?"*

```
Step 1: Search
   • Dense search ranks the annual report first (cosine similarity 0.743).
   • BM25 also ranks it first (score 5.91; the next best scores 0.31).

Step 2: RRF fusion
   • Annual report: 1/(60+1) + 1/(60+1) = 0.0328, ranked first.

Step 3: CRAG quality gate
   • 6 of the 7 question words are in the passage.
   • Score = 0.5 × 0.743 + 0.5 × 6/7 = 0.80, which is at least 0.65 -> CORRECT.
   • The other passages score below 80% of that, so only the annual report is kept.

Step 4: Answer
   • llama3.2 receives the passage as source [1] and writes:
     "The operating profit margin in 2024 was 18.4% [1]."
   • Search took 0.03 s and writing 4.35 s.
```

### B. A question the documents don't answer
With the same four documents:
> *"Who is the chief executive?"*

```
Step 1: The best passage is only a partial match -> AMBIGUOUS.
Step 2: The query is reworded to "Who the chief executive" and searched again.
Step 3: Still AMBIGUOUS (best score 0.38), so the best passage goes to the model.
Step 4: llama3.2 writes:
        "There is no information about the chief executive in the provided sources."
```

### C. A question about a figure
A picture of a slide about augmented reality was uploaded as a PNG:
> *"What is augmented reality?"*

```
Step 1: On upload, the picture becomes a one-page PDF. RapidOCR reads its words,
        and qwen2.5vl:3b describes it. Both are stored as a chunk marked "from an image".
Step 2: Search finds that chunk, and CRAG accepts it.
Step 3: The best match is a figure, so qwen2.5vl:3b is shown the slide and writes:
        "Augmented Reality is a type of technology that allows digital images
        and information to be displayed onto the physical environment. [1]"
Step 4: Opening the citation shows the slide, with a note that the text was read from an image.
```

---

## 9. Accuracy, Limits & Verification

### Measured results

| Test | Result |
| :--- | :--- |
| Questions about text, 50 practice questions (SQuAD 2.0) | 78% correct overall |
| - questions the documents answer (35) | 94% correct |
| - questions the documents don't answer (15) | 40% correctly declined |
| Charts used while tuning (22 charts, ChartQA) | 23 of 40 correct |
| **New charts (23 charts, ChartQA)** | **19 of 40 correct** |
| Automated test suite | 153 tests pass |

- **Text questions:** this is a practice set, last measured on 1 January 2027. The separate `--split test` set is for a final result.
- **Charts:** the scoring is automatic and strict. It counts "five" as wrong when the expected answer is "5", so the real share of right answers is somewhat higher.
- To repeat them: `python evaluation/answer_accuracy.py --split tune`, `python evaluation/image_accuracy.py --charts <folder>`, and `pytest`. Saved results are in `evaluation/reports/`.

### Reranker and T5 tests

Tested on 1 January 2027 with the same 50 practice questions. For the 35 that have an answer, this is how often the right passage was ranked first or reached the top 6, out of 20 search results:

| Ranking | First | In the top 6 |
| :--- | :---: | :---: |
| **Search only (used by the app)** | 27 of 35 | 32 of 35 |
| With the BGE reranker | 11 of 35 | 29 of 35 |
| With MiniLM as the reranker | 30 of 35 | 32 of 35 |

| Complete answers | Correct | Unanswerable declined | Median time |
| :--- | :---: | :---: | :---: |
| **Search only (used by the app)** | 78% | 40% | 1.07 s |
| With MiniLM as the reranker | 74% | 27% | 6.85 s |

- **BGE reranker:** it was not tested on complete answers, because its ranking was already worse. 17 of its 21 wrong first choices were from the right document but the wrong passage. The files and the scores were checked, so this is not a loading error. A likely reason is that MiniLM was trained on English question and passage pairs, while this BGE model is a general Chinese and English one. That has not been proven.
- **T5 evaluator:** it could not tell answerable from unanswerable questions (AUC 0.50, the same as guessing). It rejected 12 of the 35 answerable questions and accepted 11 of the 15 unanswerable ones. It took about 2.6 seconds per passage on the CPU while the laptop was running slowly. It was not tested on complete answers.
- **MiniLM as the CRAG evaluator:** it separated the two kinds of question better (AUC 0.85), but has not been tried in the app.
- With 50 questions, 78% and 74% are only two answers apart, so that difference alone proves little. MiniLM was also much slower.

### Image test: a page of notes

On 1 January 2027, a picture of a page of notes on object-oriented programming was uploaded to the running app, and 16 questions were asked through the API. The expected answers were written beforehand.

| Result | Questions |
| :--- | :---: |
| Fully right, including 4 of 4 correctly declined | 13 of 16 |
| Nearly right | 2 of 16 |
| Wrong | 1 of 16 |

- The upload took about 40 seconds, and most answers took 1 to 2 seconds.
- **Nearly right:** it wrote `Car ci` instead of `Car c1`, because OCR misread it. It also added a sixth advantage from the box next to the list.
- **Wrong:** for the attributes of the example car, it mixed in the values of car c1 and left out "model".
- This is one page, so it shows what can go wrong rather than how accurate the app is.

### Known limits
- **Uploaded pictures of text are read twice:** the app adds a margin around an uploaded picture, so a page of writing is also treated as a figure. Its text is stored twice, and the vision model describes the whole page, which makes the upload slower. Not fixed yet.
- **Repeated or invented descriptions:** on a page with a lot of text and a small diagram, the vision model repeated itself and listed arrows that aren't there. Nothing filters this yet.
- **Side-by-side sections:** text in neighbouring boxes can be joined line by line, so an answer may mix the two.
- **Questions without an answer:** in the practice test, the app still answered 9 of the 15 questions that the documents don't cover. Check important answers against the source.
- **Charts:** labels and printed values are read well. Adding up several bars, counting, and colours are unreliable.
- **Joined letters:** some PDFs, and files converted by the app, store "fi" or "fl" as a single character. Keyword search and the CRAG word check then miss words such as "profit". Dense search still finds them.
- **Memory:** running the search model and the vision model together can use up the memory of a 24 GB laptop, and processing then becomes very slow. Ollama also used up to 9.7 GB for `llama3.2` during a long test. Windows then grows its page file, which can fill drive C.
- **Retry setting:** `CRAG_MAX_ATTEMPTS` has no effect in the web app, which always allows two retries.
- **Access:** there is no login, so the app is meant for one computer or a trusted network.

### Possible next steps
- Stop reading uploaded pictures of text twice, and remove repeated lines from descriptions.
- Fix the joined letters during text extraction.
- Improve how the app declines questions that the documents don't answer, for example by trying MiniLM as the CRAG evaluator.
- From the project plan: choose the search method by question type, and run the remaining comparison experiments.

---

## 10. Change Log

Everything changed since the last git commit (`1b120c1`, 24 October 2026). **None of it is committed yet.** Dates of the December work come from the file dates.

### Web app (25 to 31 December 2026)
| Change | Files |
| :--- | :--- |
| Web API: upload, library, questions, streamed answers | `app/api/`, `app/services/knowledge_base.py`, `app/services/orchestrator.py`, `app/services/generator.py` |
| Word, Markdown, HTML, text, and picture uploads | `app/services/document_converter.py` |
| User interface | `frontend/` |
| Image reading with RapidOCR and Qwen | `app/services/image_reader.py`, `app/services/pipeline.py`, `app/schemas/document.py` |
| Settings for the web app and models | `app/config.py`, `.env.example` |
| RRF uses a result's position when it has no valid rank of its own | `app/retrieval/fusion_engine.py` |
| Cross-encoder (MiniLM) CRAG evaluator, not used by the app | `app/crag/evaluator.py`, `app/crag/__init__.py` |
| Accuracy tests for text and charts, with saved results | `evaluation/answer_accuracy.py`, `evaluation/image_accuracy.py`, `evaluation/data/`, `evaluation/reports/` |
| Automated tests for the web app and image reading | `tests/test_web_app.py`, `tests/test_image_reader.py`, `tests/fixtures/` |

### 1 January 2027
| Change | Files |
| :--- | :--- |
| **ColPali removed**, Qwen is the only image model (Decision 2) | Deleted `app/colpali/`, `tests/test_colpali.py`, `scripts/colpali_smoke_test.py`, `docs/COLPALI_MULTIMODAL_PLAN.md`. Cleaned up `app/services/retrieval_bridge.py`, `app/config.py`, `requirements.txt`, and comments elsewhere |
| General tests kept from the ColPali test file | `tests/test_schemas.py`, `tests/test_fusion_engine.py` |
| **BGE reranker built**, switched off (Decision 8) | `app/retrieval/reranker.py`, `app/services/orchestrator.py`, `tests/test_reranker.py` |
| **T5 evaluator can be switched on**, off by default (Decision 4) | `app/config.py`, `app/services/orchestrator.py` |
| T5 scores use a fixed scale. Before, each batch was stretched to its own best score, so the best passage always looked relevant | `app/crag/evaluator.py`, `tests/test_crag.py` |
| T5 is safe to use from several threads, and a failed load is not repeated for every question | `app/crag/evaluator.py` |
| This document rewritten to match the code. The earlier version is kept | `Architecture.md`, `docs/Architecture_2026-10-28.md` |
| Notes, settings, and model list updated | `README.md`, `.env.example`, `model-requirements.txt`, `docs/AMCRAG_Central_Project_Documentation.md` |
| Tested with a page of handwritten-style notes (section 9). No code was changed | |
| **New interface, inspired by Claude:** paste files, ask about chosen files, saved chats (Module 6) | `frontend/src/`, `frontend/index.html`, `frontend/package.json` |
| A question can be limited to several files. Before, it was one or all | `app/api/main.py`, `app/services/orchestrator.py`, `app/services/knowledge_base.py`, `app/retrieval/sparse_engine.py`, `tests/test_web_app.py` |

### On the development laptop only
These are not part of the repository:
- Ollama's models moved from drive C to `D:\ollama-models`.
- The reranker and T5 models are in `D:\amcrag-models`.
- The removed ColPali files are backed up in `D:\Projects\AMCRAG-colpali-backup`.
