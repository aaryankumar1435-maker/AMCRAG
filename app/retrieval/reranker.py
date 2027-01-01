"""Reorders search results with a cross-encoder (BAAI/bge-reranker-base).

Hybrid search compares the question and each passage separately. The reranker reads them
together, which is slower but better at telling which passage answers the question, so it
only looks at the results search has already found.
"""

import logging
import threading
from typing import List, Optional, Sequence

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "BAAI/bge-reranker-base"


class BGEReranker:
    """Scores passages against a question. Loads the model on first use."""

    def __init__(self, model_name: str = DEFAULT_MODEL, device: Optional[str] = None):
        self.model_name = model_name
        self.device = device
        self._model = None
        self._failed = False
        self._lock = threading.Lock()  # Questions are answered on several threads

    def load(self) -> bool:
        """Load the model once. Returns False if it can't be used."""
        with self._lock:
            if self._model is None and not self._failed:
                try:
                    import torch
                    from sentence_transformers import CrossEncoder

                    self._model = CrossEncoder(
                        self.model_name, device=self.device, max_length=512, activation_fn=torch.nn.Sigmoid()
                    )
                except Exception:
                    logger.exception("Could not load the reranker %s. Results keep their search order.", self.model_name)
                    self._failed = True
            return self._model is not None

    def score(self, question: str, passages: Sequence[str]) -> Optional[List[float]]:
        """Return a relevance score from 0 to 1 for each passage, or None if there is no model."""
        if not passages:
            return []
        if not self.load():
            return None
        with self._lock:
            scores = self._model.predict([(question, p) for p in passages], batch_size=8, show_progress_bar=False)
        return [float(s) for s in scores]
