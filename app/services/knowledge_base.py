"""The web app's document library: stores uploads, processes them, and searches them.

Processing runs on one background thread, so uploads return immediately. The search
engines run on a second thread of their own, for two reasons: local Qdrant storage must
be used from the thread that opened it, and a long upload is indexed in small batches
so that questions can still be answered in between.
"""

import hashlib
import json
import logging
import os
import re
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional

from app.config import Settings, default_settings
from app.schemas.chunk import DocumentChunk, ProcessedDocumentOutput
from app.services.document_converter import UnsupportedDocumentError, check_supported, write_pdf
from app.services.image_reader import ImageReader
from app.services.pipeline import DocumentProcessingPipeline

logger = logging.getLogger(__name__)

INDEX_BATCH_SIZE = 32

# The pipeline's other warnings are for the log, not for the person who uploaded the file.
READER_WARNINGS = ("Only the words in", "This document has", "The images in this")

QUEUED, PROCESSING, READY, FAILED = "queued", "processing", "ready", "failed"


class DocumentBusyError(RuntimeError):
    """The document is still being processed and can't be removed yet."""


def _safe_filename(filename: str) -> str:
    """Drop any path, and characters Windows or Linux won't allow in a file name."""
    name = re.split(r"[\\/]", filename)[-1]
    name = re.sub(r'[<>:"|?*\x00-\x1f]', "_", name).strip(" .")
    stem, ext = os.path.splitext(name)
    return f"{stem[:100].rstrip(' .') or 'document'}{ext.lower()}"


class KnowledgeBase:
    """Owns the uploaded documents and the indexes built from them."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        retriever_factory: Optional[Callable[[], object]] = None,
        image_reader: Optional[ImageReader] = None,
    ):
        self.settings = settings or default_settings
        self.root = self.settings.get_library_path()
        self.uploads = self.root / "uploads"
        self.uploads.mkdir(exist_ok=True)
        self.pipeline_settings = self.settings.model_copy(
            update={
                "uploads_dir": self.uploads.resolve(),
                "processed_dir": (self.root / "processed").resolve(),
                "page_images_dir": (self.root / "page_images").resolve(),
            }
        )
        if image_reader is None and self.settings.read_images:
            image_reader = ImageReader(self.settings)
        self.image_reader = image_reader
        self.pipeline = DocumentProcessingPipeline(settings=self.pipeline_settings, image_reader=image_reader)

        self._registry_path = self.root / "library.json"
        self._lock = threading.RLock()
        self._documents: Dict[str, dict] = self._load_registry()

        self._retriever_factory = retriever_factory or self._create_retriever
        self._retriever = None
        self._chunks: Dict[str, List[DocumentChunk]] = {}
        self.engine_status = "loading"
        self._closing = False
        self._ingest_thread = ThreadPoolExecutor(1, thread_name_prefix="ingest")
        self._engine_thread = ThreadPoolExecutor(1, thread_name_prefix="engine")

    # ------------------------------------------------------------------ lifecycle

    def start(self) -> None:
        """Load the search engines in the background and resume interrupted uploads."""
        self._engine_thread.submit(self._warm_up)
        with self._lock:
            unfinished = [d["id"] for d in self._documents.values() if d["status"] in (QUEUED, PROCESSING)]
        for document_id in unfinished:
            self._update(document_id, status=QUEUED, progress=None)
            self._ingest_thread.submit(self._ingest, document_id)

    def close(self) -> None:
        self._closing = True
        self._ingest_thread.shutdown(wait=False, cancel_futures=True)

        def close_store():
            if self._retriever is not None:
                self._retriever.dense_engine.client.close()

        if self.image_reader is not None:
            self.image_reader.close()
        self._engine_thread.submit(close_store).result()
        self._engine_thread.shutdown(wait=True)

    # ------------------------------------------------------------------ documents

    def list_documents(self) -> List[dict]:
        with self._lock:
            documents = [self._public(d) for d in self._documents.values()]
        return sorted(documents, key=lambda d: d["uploaded_at"], reverse=True)

    def get_document(self, document_id: str) -> Optional[dict]:
        with self._lock:
            document = self._documents.get(document_id)
            return self._public(document) if document else None

    def add_document(self, filename: str, data: bytes) -> dict:
        """Store an upload and queue it. Uploading the same file twice returns the first one."""
        name = _safe_filename(filename)
        check_supported(name, data)
        content_hash = hashlib.sha256(data).hexdigest()
        document_id = f"doc_{content_hash[:16]}"

        with self._lock:
            existing = self._documents.get(document_id)
            if existing and existing["status"] != FAILED:
                return {**self._public(existing), "already_uploaded": True}
            folder = self.uploads / document_id
            shutil.rmtree(folder, ignore_errors=True)
            folder.mkdir(parents=True)
            (folder / name).write_bytes(data)
            self._documents[document_id] = {
                "id": document_id,
                "name": name,
                "size_bytes": len(data),
                "uploaded_at": datetime.now(timezone.utc).isoformat(),
                "status": QUEUED,
                "progress": None,
                "page_count": 0,
                "chunk_count": 0,
                "warning": None,
                "error": None,
                "index_id": None,
            }
            self._save_registry()
            document = self._public(self._documents[document_id])
        self._ingest_thread.submit(self._ingest, document_id)
        return document

    def delete_document(self, document_id: str) -> bool:
        with self._lock:
            document = self._documents.get(document_id)
            if document is None:
                return False
            if document["status"] in (QUEUED, PROCESSING):
                raise DocumentBusyError("This document is still being processed. Remove it once it's done.")
            del self._documents[document_id]
            self._save_registry()

        index_id = document["index_id"]
        if index_id:
            self._engine_thread.submit(self._remove_from_index, index_id).result()
            shutil.rmtree(self.pipeline_settings.page_images_dir / index_id, ignore_errors=True)
            (self.pipeline_settings.processed_dir / f"{index_id}.json").unlink(missing_ok=True)
        shutil.rmtree(self.uploads / document_id, ignore_errors=True)
        return True

    def page_image(self, document_id: str, page: int) -> Optional[Path]:
        with self._lock:
            document = self._documents.get(document_id)
        if not document or not document["index_id"] or page < 1:
            return None
        path = (
            self.pipeline_settings.page_images_dir
            / document["index_id"]
            / f"page_{page:03d}.{self.settings.image_format}"
        )
        return path if path.is_file() else None

    def figure_image(self, document_id: str, page: int, area: List[float]) -> Optional[bytes]:
        """Cut a figure out of the document's page, or None if it can't be read."""
        with self._lock:
            document = self._documents.get(document_id)
        if not document:
            return None
        path = (self.uploads / document_id / document["name"]).with_suffix(".pdf")
        try:
            return ImageReader.figure(path, page, area)
        except Exception:
            logger.exception("Could not open the figure on page %s of %s", page, document_id)
            return None

    # ------------------------------------------------------------------ search

    def search(self, query: str, document_ids: Optional[List[str]] = None, top_k: int = 10) -> list:
        """Hybrid search over ready documents, optionally limited to some of them."""
        with self._lock:
            ready = [
                d["index_id"]
                for d in self._documents.values()
                if d["status"] == READY and (document_ids is None or d["id"] in document_ids)
            ]
        if not ready:
            return []
        return self._engine_thread.submit(self._search, query, ready, document_ids is not None, top_k).result()

    def sample(self, document_ids: List[str], count: int) -> List[DocumentChunk]:
        """Return passages spread evenly through the given documents, in reading order."""
        with self._lock:
            index_ids = [self._documents[i]["index_id"] for i in document_ids if i in self._documents]
        if not index_ids:
            return []

        def pick():
            self._engines()
            each = max(1, count // len(index_ids))
            picked = []
            for index_id in index_ids[:count]:
                chunks = self._chunks.get(index_id, [])
                step = max(1.0, len(chunks) / each)
                picked += [chunks[int(i * step)] for i in range(min(each, len(chunks)))]
            return picked

        return self._engine_thread.submit(pick).result()

    def owner_of(self, index_id: str) -> Optional[dict]:
        """Find the uploaded document behind a search result."""
        with self._lock:
            for document in self._documents.values():
                if document["index_id"] == index_id:
                    return self._public(document)
        return None

    # ------------------------------------------------------------------ ingest thread

    def _ingest(self, document_id: str) -> None:
        try:
            self._process(document_id)
        except UnsupportedDocumentError as exc:
            self._update(document_id, status=FAILED, progress=None, error=str(exc))
        except Exception:
            if self._closing:  # Leave it as "processing" so the next start resumes it.
                return
            logger.exception("Processing %s failed", document_id)
            self._update(
                document_id,
                status=FAILED,
                progress=None,
                error="Something went wrong while processing this file. The server log has the details.",
            )

    def _process(self, document_id: str) -> None:
        with self._lock:
            name = self._documents[document_id]["name"]
        source = self.uploads / document_id / name
        self._update(document_id, status=PROCESSING, progress="Reading pages")

        pdf_path = source
        if source.suffix.lower() != ".pdf":
            pdf_path = source.with_suffix(".pdf")
            write_pdf(source, pdf_path, document_id)

        output = self.pipeline.process_file(
            pdf_path,
            force_reprocess=True,
            on_progress=lambda step: self._update(document_id, progress=step),
        )
        if output.status == "failed":
            message = output.error_message or ""
            logger.error("Extraction failed for %s: %s", document_id, message)
            if "password" in message.lower() or "encrypted" in message.lower():
                raise UnsupportedDocumentError("This PDF is password-protected. Remove the password and try again.")
            raise UnsupportedDocumentError("This file is damaged and can't be read.")
        self._update(document_id, index_id=output.document_id)
        if not output.chunks:
            raise UnsupportedDocumentError(
                "No readable text was found in this file, including in its images."
                if self.image_reader
                else "No text found. This looks like a scan, and reading images is turned off."
            )

        index_id, chunks = output.document_id, output.chunks
        for start in range(0, len(chunks), INDEX_BATCH_SIZE):
            self._update(document_id, progress=f"Indexing {start * 100 // len(chunks)}%")
            batch = chunks[start : start + INDEX_BATCH_SIZE]
            self._engine_thread.submit(self._index_dense, batch).result()
        self._engine_thread.submit(self._index_sparse, index_id, chunks).result()

        # Converted files never contain scans; a short last page can look like one.
        scanned_pages = output.ocr_needed and pdf_path == source
        warnings = [w for w in output.warnings if w.startswith(READER_WARNINGS)]
        if scanned_pages:
            warnings.append("Some pages look scanned, so their text may be missing.")
        self._update(
            document_id,
            status=READY,
            progress=None,
            error=None,
            page_count=output.metadata.page_count,
            chunk_count=len(chunks),
            warning=" ".join(warnings) or None,
        )

    # ------------------------------------------------------------------ engine thread

    def _create_retriever(self):
        from app.retrieval.hybrid_retriever import HybridTextRetriever

        # BM25 is rebuilt from the processed chunks on start, so it is not saved separately.
        return HybridTextRetriever(
            dense_model_name=self.settings.dense_model_name,
            qdrant_path=str(self.root / "qdrant"),
            bm25_index_path=None,
        )

    def _engines(self):
        if self._retriever is None:
            retriever = self._retriever_factory()
            with self._lock:
                ready = [d["index_id"] for d in self._documents.values() if d["status"] == READY]
            for index_id in ready:
                path = self.pipeline_settings.processed_dir / f"{index_id}.json"
                try:
                    output = ProcessedDocumentOutput.model_validate_json(path.read_text(encoding="utf-8"))
                    self._chunks[index_id] = output.chunks
                except (OSError, ValueError):
                    logger.exception("Could not reload %s for keyword search", index_id)
            self._retriever = retriever
            self._rebuild_sparse()
            self.engine_status = "ready"
        return self._retriever

    def _warm_up(self) -> None:
        try:
            self._engines()
        except Exception:
            logger.exception("The search engine failed to load")
            self.engine_status = "failed"

    def _index_dense(self, chunks: List[DocumentChunk]) -> None:
        self._engines().dense_engine.index_chunks(chunks)

    def _index_sparse(self, index_id: str, chunks: List[DocumentChunk]) -> None:
        self._engines()
        self._chunks[index_id] = chunks
        self._rebuild_sparse()

    def _rebuild_sparse(self) -> None:
        """BM25's index_chunks replaces its whole corpus, so always give it every document."""
        sparse = self._retriever.sparse_engine
        everything = [chunk for chunks in self._chunks.values() for chunk in chunks]
        if everything:
            sparse.index_chunks(everything, save_to_disk=False)
        else:
            sparse.bm25, sparse.corpus_chunks = None, []

    def _remove_from_index(self, index_id: str) -> None:
        from qdrant_client.http import models as qmodels

        dense = self._engines().dense_engine
        dense.client.delete(
            collection_name=dense.collection_name,
            points_selector=qmodels.FilterSelector(
                filter=qmodels.Filter(
                    must=[qmodels.FieldCondition(key="document_id", match=qmodels.MatchValue(value=index_id))]
                )
            ),
        )
        self._chunks.pop(index_id, None)
        self._rebuild_sparse()

    def _search(self, query: str, index_ids: List[str], limited: bool, top_k: int) -> list:
        from qdrant_client.http import models as qmodels

        engines = self._engines()
        # Limiting to ready documents keeps half-indexed uploads out of the results.
        only_ready = qmodels.Filter(
            must=[qmodels.FieldCondition(key="document_id", match=qmodels.MatchAny(any=index_ids))]
        )
        dense = engines.dense_engine.search(query, top_k=25, filters=only_ready)
        sparse = engines.sparse_engine.search(
            query, top_k=25, filters={"document_id": index_ids} if limited else None
        )
        allowed = set(index_ids)
        sparse = [c for c in sparse if c.document_id in allowed]
        return engines.fusion_engine.fuse(dense, sparse, top_k=top_k)

    # ------------------------------------------------------------------ registry

    @staticmethod
    def _public(document: dict) -> dict:
        return {k: v for k, v in document.items() if k != "index_id"}

    def _update(self, document_id: str, **changes) -> None:
        with self._lock:
            self._documents[document_id].update(changes)
            self._save_registry()

    def _load_registry(self) -> Dict[str, dict]:
        if not self._registry_path.exists():
            return {}
        return json.loads(self._registry_path.read_text(encoding="utf-8"))

    def _save_registry(self) -> None:
        temporary = self._registry_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self._documents, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(temporary, self._registry_path)
