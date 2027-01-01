"""Answers a question: search, check the evidence with CRAG, search again if needed, write."""

import logging
import re
import time
from typing import Dict, Iterator, List, Optional, Tuple, Union

from app.config import Settings, default_settings
from app.crag.controller import CRAGController
from app.crag.evaluator import BaseCRAGEvaluator, HeuristicCRAGEvaluator, T5CRAGEvaluator
from app.retrieval.reranker import BGEReranker
from app.schemas.retrieval import RetrievalCandidate
from app.services.generator import GeneratorUnavailableError, OllamaGenerator
from app.services.knowledge_base import KnowledgeBase

logger = logging.getLogger(__name__)

# Passages scoring below this share of the best one are dropped. Small models tend to cite
# loosely related passages by mistake when they are given them.
RELEVANCE_CUTOFF = 0.8
OVERVIEW_PASSAGES = 12
# Search results to fetch: more when a reranker is there to pick the best of them.
SEARCH_RESULTS, SEARCH_RESULTS_TO_RERANK = 10, 20
# Passages checked by CRAG when a model ranks or scores them. Each one takes time.
JUDGED_PASSAGES = 6
# Look at a figure itself when it is among this many best matches.
FIGURE_RANKS = 2
_FIGURE_WORDS = set(
    "arrow arrows bar bars chart color colors colour colours column columns diagram figure flowchart graph "
    "image legend line lines photo picture pie plot segment slice".split()
)

_OVERVIEW_WORDS = set("summarize summarise summary overview gist tldr points".split())
_DOCUMENT_WORDS = set("document documents doc docs file files pdf paper report text".split())
_FILLER_WORDS = set(
    "a about all an and are brief can cover covers could do does entire for give in is it key main me "
    "my of please provide quick s say short tell that the these this to uploaded what whole write you".split()
)

NO_EVIDENCE_ANSWER = (
    "I couldn't find anything in your documents that answers this. "
    "Try different wording, or add a document that covers it."
)


class _ScoredOnce(BaseCRAGEvaluator):
    """Remembers scores while one question is answered, so a retry only scores new passages."""

    def __init__(self, evaluator: BaseCRAGEvaluator):
        self.evaluator = evaluator
        self.known = {}

    def evaluate_candidate(self, query, candidate):
        return self.evaluate_batch(query, [candidate])[0]

    def evaluate_batch(self, query, candidates):
        new = [c for c in candidates if c.candidate_id not in self.known]
        self.known.update((e.candidate_id, e) for e in self.evaluator.evaluate_batch(query, new))
        return [self.known[c.candidate_id] for c in candidates]


class QuestionAnswerer:
    """Runs the question workflow and reports each step as an event."""

    def __init__(
        self,
        knowledge_base: KnowledgeBase,
        generator: OllamaGenerator,
        settings: Optional[Settings] = None,
        reranker: Optional[BGEReranker] = None,
        evaluator: Optional[BaseCRAGEvaluator] = None,
    ):
        self.knowledge_base = knowledge_base
        self.generator = generator
        self.settings = settings or default_settings
        if reranker is None and self.settings.reranker_model:
            reranker = BGEReranker(self.settings.reranker_model)
        self.reranker = reranker
        if evaluator is None:
            use_t5 = self.settings.crag_evaluator == "t5"
            evaluator = T5CRAGEvaluator(self.settings.crag_t5_model) if use_t5 else HeuristicCRAGEvaluator()
        self.evaluator = evaluator

    def answer(self, question: str, document_ids: Union[str, List[str], None] = None) -> Iterator[dict]:
        """Yield events: one ``evidence``, any number of ``token``, then one ``done``.

        ``document_ids`` limits the search to one document or a list of them.

        ``done.mode`` is "written" (by the model), "passages" (the model was unavailable, so
        only the sources are shown), or "no_evidence".
        """
        if isinstance(document_ids, str):
            document_ids = [document_ids]
        started = time.perf_counter()
        overview = self._overview_target(question, document_ids)
        if overview is not None:
            evidence = {
                "verdict": "overview",
                "searches": [],
                "sources": self._sources(self.knowledge_base.sample(overview, OVERVIEW_PASSAGES), {}),
            }
        else:
            evidence = self._find_evidence(question, document_ids)
        sources = evidence["sources"]
        searched_at = time.perf_counter()
        yield {"type": "evidence", **evidence}

        mode, notice = "written", None
        if not sources:
            mode = "no_evidence"
            yield {"type": "token", "text": NO_EVIDENCE_ANSWER}
        else:
            wrote_any = False
            try:
                for text in self.generator.stream(question, sources, self._figure(evidence, sources)):
                    wrote_any = True
                    yield {"type": "token", "text": text}
            except GeneratorUnavailableError as exc:
                notice = str(exc)
                mode = "written" if wrote_any else "passages"

        finished = time.perf_counter()
        yield {
            "type": "done",
            "mode": mode,
            "notice": notice,
            "seconds": {
                "search": round(searched_at - started, 2),
                "writing": round(finished - searched_at, 2),
            },
        }

    def _figure(self, evidence: dict, sources: List[dict]) -> Optional[Tuple[int, bytes]]:
        """Return the figure the question is about, if a figure is among the best matches."""
        if evidence["verdict"] == "overview":
            return None
        for source in sources[:FIGURE_RANKS]:
            if source["area"]:
                image = self.knowledge_base.figure_image(source["document_id"], source["page"], source["area"])
                return (source["number"], image) if image else None
        return None

    def _overview_target(self, question: str, document_ids: Optional[List[str]]) -> Optional[List[str]]:
        """Return the documents to summarize, or None if this is a question to search for.

        "Summarize the handbook" is about a whole document, and searching for those words
        finds nothing useful. "Summarize the refund policy" names a topic, so it is searched.
        """
        words = set(re.findall(r"\w+", question.lower()))
        asks_about_file = "about" in words and words & _DOCUMENT_WORDS
        if not (words & _OVERVIEW_WORDS or asks_about_file):
            return None

        ready = [
            d
            for d in self.knowledge_base.list_documents()
            if d["status"] == "ready" and (document_ids is None or d["id"] in document_ids)
        ]
        name_words = {d["id"]: set(re.findall(r"[^\W_]+", d["name"].lower())) for d in ready}
        topic = words - _OVERVIEW_WORDS - _FILLER_WORDS
        matches = {i: len(topic & names) for i, names in name_words.items()}
        best = max(matches.values(), default=0)
        targets = [i for i, count in matches.items() if count == best]
        for target in targets:
            topic -= name_words[target]
        return None if topic - _DOCUMENT_WORDS else targets

    def _find_evidence(self, question: str, document_ids: Optional[List[str]]) -> dict:
        """Search, and search again with a reworded query while CRAG finds the results lacking."""
        # A new controller each time: its reformulator remembers past queries, and that
        # history must not carry over between questions.
        controller = CRAGController(evaluator=_ScoredOnce(self.evaluator))
        found: Dict[str, RetrievalCandidate] = {}
        rank_scores: Dict[str, float] = {}
        searches: List[str] = []
        query, attempt = question, 0

        while True:
            searches.append(query)
            for candidate in self._search(query, document_ids):
                found.setdefault(candidate.candidate_id, candidate)
            # Evidence from earlier searches is kept, so a retry can only add to it.
            # Relevance is always judged against the original question.
            judged = self._best_first(question, found, rank_scores)
            result = controller.process_candidates(question, judged, attempt)
            if not result.needs_correction:
                break
            query, attempt = result.reformulated_query, attempt + 1

        scores = {e.candidate_id: e.relevance_score for e in result.decision.candidate_evaluations}
        accepted = []
        if result.can_proceed_to_generation:
            accepted = sorted(result.accepted_candidates, key=lambda c: scores[c.candidate_id], reverse=True)
            cutoff = scores[accepted[0].candidate_id] * RELEVANCE_CUTOFF if accepted else 0
            accepted = [c for c in accepted if scores[c.candidate_id] >= cutoff]
            if rank_scores:
                accepted.sort(key=lambda c: rank_scores[c.candidate_id], reverse=True)
        if not accepted and set(re.findall(r"[a-z]+", question.lower())) & _FIGURE_WORDS:
            # "Which bar is the longest?" shares no words with the chart. Let the model look at it.
            accepted = [c for c in found.values() if c.metadata.get("bbox")][:1]
        return {
            "verdict": result.decision.label.lower(),
            "searches": searches,
            "sources": self._sources(accepted[: self.settings.answer_max_sources], scores),
        }

    def _best_first(self, question: str, found: dict, rank_scores: Dict[str, float]) -> List[RetrievalCandidate]:
        """Return the passages CRAG should judge. New reranker scores are added to ``rank_scores``."""
        candidates = list(found.values())
        if self.reranker is not None:
            new = [c for c in candidates if c.candidate_id not in rank_scores]
            scores = self.reranker.score(question, [c.get_evaluable_content() for c in new])
            if scores is not None:
                rank_scores.update((c.candidate_id, s) for c, s in zip(new, scores))
                candidates.sort(key=lambda c: rank_scores[c.candidate_id], reverse=True)
                return candidates[:JUDGED_PASSAGES]
        if isinstance(self.evaluator, HeuristicCRAGEvaluator):
            return candidates
        return sorted(candidates, key=lambda c: c.retrieval_rank)[:JUDGED_PASSAGES]

    def _search(self, query: str, document_ids: Optional[List[str]]) -> List[RetrievalCandidate]:
        top_k = SEARCH_RESULTS_TO_RERANK if self.reranker else SEARCH_RESULTS
        results = self.knowledge_base.search(query, document_ids, top_k)
        return [
            RetrievalCandidate(
                candidate_id=r.chunk_id,
                document_id=r.document_id,
                source_filename=r.source_filename or "",
                page_start=r.page_start,
                page_end=r.page_end,
                candidate_type="text_chunk",
                text=r.text,
                retrieval_method="rrf",
                retrieval_rank=rank,
                # The evaluator expects a 0-1 relevance score. The fused RRF score tops out
                # around 0.03, which it would read as irrelevant, so use cosine similarity.
                retrieval_score=r.dense_score,
                metadata=r.metadata,
            )
            for rank, r in enumerate(results, start=1)
        ]

    def _sources(self, candidates: list, scores: Dict[str, float]) -> List[dict]:
        sources = []
        for candidate in candidates:
            document = self.knowledge_base.owner_of(candidate.document_id)
            if document is None:  # Removed while this question was running
                continue
            sources.append(
                {
                    "number": len(sources) + 1,
                    "document_id": document["id"],
                    "document_name": document["name"],
                    "page": candidate.page_start or 1,
                    "text": candidate.text or "",
                    "area": candidate.metadata.get("bbox") if candidate.metadata.get("from_image") else None,
                    "from_image": bool(candidate.metadata.get("from_image")),
                    "relevance": scores.get(getattr(candidate, "candidate_id", "")),
                }
            )
        return sources
