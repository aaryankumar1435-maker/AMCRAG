"""Tests for the web app: uploads, search across documents, answers, and the HTTP API.

Uses the real Qdrant, BM25, and CRAG code. Only the two models are replaced: embeddings by
a word-hashing encoder, and the answer model by a fake Ollama transport.
"""

import io
import json
import re
import time
import zlib

import httpx
import numpy as np
import pytest
from docx import Document
from fastapi.testclient import TestClient

from app.api.main import create_app
from app.config import Settings
from app.crag.evaluator import BaseCRAGEvaluator
from app.schemas.crag import CandidateEvaluation
from app.services.document_converter import fitz
from app.services.generator import OllamaGenerator
from app.services.knowledge_base import KnowledgeBase, _safe_filename
from app.services.orchestrator import QuestionAnswerer


class WordHashEncoder:
    """Texts that share words get similar vectors."""

    def __init__(self, *_, **__):
        pass

    def get_embedding_dimension(self):
        return 256

    def _one(self, text):
        vector = np.zeros(256, dtype=np.float32)
        for word in re.findall(r"\w+", text.lower().split("relevant passages: ")[-1]):
            vector[zlib.crc32(word.encode()) % 256] += 1
        return vector / (np.linalg.norm(vector) or 1)

    def encode(self, texts, **_):
        return self._one(texts) if isinstance(texts, str) else np.stack([self._one(t) for t in texts])


class FakeOllama:
    def __init__(self):
        self.up = True
        self.requests = []

    def __call__(self, request):
        if not self.up:
            raise httpx.ConnectError("refused")
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "test-model:latest"}]})
        self.requests.append(json.loads(request.content))
        words = ["Within ", "30 days ", "[1]."]
        return httpx.Response(200, text="\n".join(json.dumps({"message": {"content": w}}) for w in words))


@pytest.fixture
def ollama():
    return FakeOllama()


@pytest.fixture
def make_client(tmp_path, monkeypatch, ollama):
    monkeypatch.setattr("app.retrieval.dense_engine.SentenceTransformer", WordHashEncoder)

    def make(**overrides):
        settings = Settings(
            _env_file=None, base_dir=tmp_path, library_dir=tmp_path / "library", render_dpi=72,
            llm_model="test-model", **{"read_images": False, **overrides},
        )
        client = httpx.Client(transport=httpx.MockTransport(ollama), base_url="http://ollama")
        return TestClient(create_app(settings, KnowledgeBase(settings), OllamaGenerator(settings, client)))

    return make


@pytest.fixture
def client(make_client):
    with make_client() as c:
        yield c


def pdf_bytes(*pages, **save_options):
    doc = fitz.open()
    for text in pages:
        doc.new_page().insert_textbox(fitz.Rect(50, 50, 550, 800), text, fontsize=11)
    return doc.tobytes(**save_options)


def upload(client, name, data, expect="ready"):
    response = client.post("/api/documents", files={"file": (name, data)})
    assert response.status_code == 202, response.text
    document_id = response.json()["id"]
    deadline = time.time() + 30
    while time.time() < deadline:
        document = client.get(f"/api/documents/{document_id}").json()
        if document["status"] in ("ready", "failed"):
            assert document["status"] == expect, document
            return document
        time.sleep(0.02)
    raise AssertionError(f"still {document['status']}")


REFUNDS = "Refund policy. Customers may return purchased items within 30 days of delivery for a full refund."
LEAVE = "Leave policy. Employees receive 24 days of paid annual leave each calendar year."


def ask(client, question, **extra):
    response = client.post("/api/query", json={"question": question, **extra})
    assert response.status_code == 200, response.text
    return response.json()


def test_upload_ask_and_open_the_cited_page(client, ollama):
    doc = upload(client, "policy.pdf", pdf_bytes("Cover page for the handbook, nothing else.", REFUNDS))
    assert doc["page_count"] == 2

    answer = ask(client, "return purchased items refund days")
    assert answer["mode"] == "written"
    assert answer["answer"] == "Within 30 days [1]."
    source = answer["sources"][0]
    assert (source["document_id"], source["document_name"], source["page"]) == (doc["id"], "policy.pdf", 2)
    assert "30 days" in ollama.requests[0]["messages"][1]["content"]

    image = client.get(f"/api/documents/{doc['id']}/pages/2")
    assert image.headers["content-type"] == "image/png"
    assert client.get(f"/api/documents/{doc['id']}/pages/3").status_code == 404


def test_second_upload_keeps_the_first_searchable(client):
    upload(client, "refunds.pdf", pdf_bytes(REFUNDS))
    upload(client, "leave.pdf", pdf_bytes(LEAVE))
    corpus = client.app.state.knowledge_base._retriever.sparse_engine.corpus_chunks
    assert {c.source_filename for c in corpus} == {"refunds.pdf", "leave.pdf"}
    assert ask(client, "return purchased items refund")["sources"][0]["document_name"] == "refunds.pdf"
    assert ask(client, "employees paid annual leave")["sources"][0]["document_name"] == "leave.pdf"


def test_question_can_be_limited_to_one_document(client):
    upload(client, "refunds.pdf", pdf_bytes(REFUNDS))
    leave = upload(client, "leave.pdf", pdf_bytes(LEAVE))
    answer = ask(client, "days policy", document_id=leave["id"])
    assert {s["document_name"] for s in answer["sources"]} == {"leave.pdf"}


def test_question_can_be_limited_to_several_documents(client):
    refunds = upload(client, "refunds.pdf", pdf_bytes(REFUNDS))
    leave = upload(client, "leave.pdf", pdf_bytes(LEAVE))
    upload(client, "travel.pdf", pdf_bytes("Travel policy. Trips longer than 5 days need approval."))

    def searched(question, *ids):
        return {s["document_name"] for s in ask(client, question, document_ids=list(ids))["sources"]}

    assert searched("days policy", refunds["id"], leave["id"]) <= {"refunds.pdf", "leave.pdf"}
    assert searched("Summarize these documents", refunds["id"], leave["id"]) == {"refunds.pdf", "leave.pdf"}
    assert searched("trips days approval policy") == {"travel.pdf"}, "An empty list searches everything"
    missing = client.post("/api/query", json={"question": "x", "document_ids": [leave["id"], "nope"]})
    assert missing.status_code == 404


def test_word_text_and_markdown_files_are_readable(client):
    word = Document()
    word.add_heading("Warranty", 1)
    word.add_paragraph("Laptops carry a warranty lasting two years.")
    table = word.add_table(1, 2)
    table.cell(0, 0).text, table.cell(0, 1).text = "Battery", "eighteen months"
    buffer = io.BytesIO()
    word.save(buffer)
    upload(client, "warranty.docx", buffer.getvalue())
    text_file = upload(client, "parking.txt", "Parking costs ₹500 monthly.\nCafé visitors park free.".encode())
    assert text_file["warning"] is None
    upload(client, "travel.md", b"# Travel\n\nFlights need **manager** approval.")

    assert "eighteen months" in ask(client, "battery eighteen months")["sources"][0]["text"]
    parking = ask(client, "parking costs monthly")["sources"][0]
    assert parking["document_name"] == "parking.txt"
    assert "₹500" in parking["text"] and "Café" in parking["text"]
    assert ask(client, "flights need manager approval")["sources"][0]["document_name"] == "travel.md"


def test_whole_document_requests_read_that_document(client):
    upload(client, "refunds.pdf", pdf_bytes(REFUNDS))
    leave = upload(client, "Employee Handbook.pdf", pdf_bytes(LEAVE, "Remote work needs manager approval."))

    def summarized(question, **extra):
        answer = ask(client, question, **extra)
        return answer["verdict"], {s["document_name"] for s in answer["sources"]}

    handbook = {"Employee Handbook.pdf"}
    assert summarized("Summarize the handbook") == ("overview", handbook)
    assert summarized("What is this document about?", document_id=leave["id"]) == ("overview", handbook)
    assert summarized("Give me an overview of my documents") == ("overview", handbook | {"refunds.pdf"})
    # Naming a topic is a search, not a summary of everything.
    assert summarized("Summarize the annual leave policy")[0] != "overview"


def test_weak_matches_are_not_given_to_the_model(client):
    upload(client, "refunds.pdf", pdf_bytes(REFUNDS))
    upload(client, "leave.pdf", pdf_bytes(LEAVE))
    answer = ask(client, "customers may return purchased items within 30 days")
    assert [s["document_name"] for s in answer["sources"]] == ["refunds.pdf"]


def test_unrelated_question_is_refused_without_calling_the_model(client, ollama):
    upload(client, "refunds.pdf", pdf_bytes(REFUNDS))
    answer = ask(client, "volcano eruption magma temperature")
    assert answer["mode"] == "no_evidence"
    assert answer["sources"] == []
    assert len(answer["searches"]) == 3  # the first search plus two corrections
    assert ollama.requests == []


def test_shows_passages_when_the_model_is_down(client, ollama):
    upload(client, "refunds.pdf", pdf_bytes(REFUNDS))
    ollama.up = False
    answer = ask(client, "return purchased items refund")
    assert answer["mode"] == "passages"
    assert "Start Ollama" in answer["notice"]
    assert answer["sources"]
    assert "Start Ollama" in client.get("/api/health").json()["model_problem"]


def test_stream_sends_evidence_then_text_then_done(client):
    upload(client, "refunds.pdf", pdf_bytes(REFUNDS))
    response = client.post("/api/query/stream", json={"question": "return purchased items refund"})
    events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
    assert [e["type"] for e in events] == ["evidence", "token", "token", "token", "done"]


def test_unusable_files_are_explained(client):
    def rejected(name, data):
        response = client.post("/api/documents", files={"file": (name, data)})
        assert response.status_code == 415
        return response.json()["detail"]

    assert "isn't supported" in rejected("song.mp3", b"x")
    assert "isn't a PNG or JPG" in rejected("photo.png", b"x")
    assert "isn't a PDF" in rejected("fake.pdf", b"hello")
    assert "isn't a Word document" in rejected("fake.docx", b"hello")
    assert "empty" in rejected("empty.txt", b"  \n")

    locked = pdf_bytes(REFUNDS, encryption=fitz.PDF_ENCRYPT_AES_256, user_pw="a", owner_pw="b")
    assert "password" in upload(client, "locked.pdf", locked, expect="failed")["error"]
    assert "scan" in upload(client, "scan.pdf", pdf_bytes(""), expect="failed")["error"]


def test_size_limit(make_client):
    with make_client(max_upload_mb=1) as client:
        response = client.post("/api/documents", files={"file": ("big.txt", b"a" * (1024 * 1024 + 1))})
        assert response.status_code == 413


def test_same_file_twice_is_stored_once(client):
    data = pdf_bytes(REFUNDS)
    first = upload(client, "a.pdf", data)
    again = client.post("/api/documents", files={"file": ("b.pdf", data)}).json()
    assert again["id"] == first["id"] and again["already_uploaded"]
    assert len(client.get("/api/documents").json()) == 1


def test_delete_removes_files_and_search_results(client, tmp_path):
    refunds = upload(client, "refunds.pdf", pdf_bytes(REFUNDS))
    upload(client, "leave.pdf", pdf_bytes(LEAVE))
    assert client.delete(f"/api/documents/{refunds['id']}").status_code == 204
    assert client.delete(f"/api/documents/{refunds['id']}").status_code == 404

    names = {s["document_name"] for s in ask(client, "policy days refund return")["sources"]}
    assert names <= {"leave.pdf"}
    library = tmp_path / "library"
    assert len(list((library / "uploads").iterdir())) == 1
    assert len(list((library / "page_images").iterdir())) == 1
    assert len(list((library / "processed").glob("doc_*.json"))) == 1


def test_library_survives_a_restart(make_client):
    with make_client() as client:
        upload(client, "refunds.pdf", pdf_bytes(REFUNDS))
        upload(client, "leave.pdf", pdf_bytes(LEAVE))
    with make_client() as client:
        assert len(client.get("/api/documents").json()) == 2
        assert ask(client, "return purchased items refund")["sources"][0]["document_name"] == "refunds.pdf"


def test_interrupted_upload_resumes_on_start(make_client, tmp_path):
    with make_client() as client:
        doc = upload(client, "refunds.pdf", pdf_bytes(REFUNDS))
    registry = tmp_path / "library" / "library.json"
    state = json.loads(registry.read_text(encoding="utf-8"))
    state[doc["id"]]["status"] = "processing"
    registry.write_text(json.dumps(state), encoding="utf-8")
    with make_client() as client:
        deadline = time.time() + 30
        while client.get(f"/api/documents/{doc['id']}").json()["status"] != "ready":
            assert time.time() < deadline
            time.sleep(0.02)


def test_asking_without_documents_or_text(client):
    assert client.post("/api/query", json={"question": "anything"}).status_code == 409
    upload(client, "refunds.pdf", pdf_bytes(REFUNDS))
    assert client.post("/api/query", json={"question": "   "}).status_code == 422
    assert client.post("/api/query", json={"question": "x", "document_id": "nope"}).status_code == 404


@pytest.mark.parametrize(
    "given, stored",
    [
        ("../../etc/passwd.txt", "passwd.txt"),
        ("C:\\Users\\me\\Report.PDF", "Report.pdf"),
        ('a<b>:"c".md', "a_b___c_.md"),
        (".pdf", "pdf"),
    ],
)
def test_file_names_cannot_escape_the_library(given, stored):
    assert _safe_filename(given) == stored


class FakeReader:
    """Finds one figure on page 1, described in words the question may not use."""

    def __init__(self):
        from app.config import default_settings
        from app.services.image_reader import ImageReader

        self.reader = ImageReader(
            default_settings.model_copy(update={"vision_model": ""}), ocr=lambda _: "Rainfall by month January June"
        )

    def read(self, *args):
        return self.reader.read(*args)

    def close(self):
        self.reader.close()


@pytest.fixture
def figure_client(tmp_path, monkeypatch, ollama):
    monkeypatch.setattr("app.retrieval.dense_engine.SentenceTransformer", WordHashEncoder)
    settings = Settings(
        _env_file=None, base_dir=tmp_path, library_dir=tmp_path / "library", render_dpi=72,
        llm_model="test-model", vision_model="test-vision",
    )
    generator = OllamaGenerator(settings, httpx.Client(transport=httpx.MockTransport(ollama), base_url="http://ollama"))
    with TestClient(create_app(settings, KnowledgeBase(settings, image_reader=FakeReader()), generator)) as c:
        yield c


def picture():
    pixmap = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 400, 300), False)
    pixmap.clear_with(180)
    return pixmap.tobytes("png")


@pytest.mark.parametrize("question", ["rainfall by month in January", "Which bar is the longest?"])
def test_figure_questions_are_answered_by_looking_at_the_figure(figure_client, ollama, question):
    chart = upload(figure_client, "chart.png", picture())
    answer = ask(figure_client, question, document_id=chart["id"])
    assert answer["mode"] == "written" and answer["sources"][0]["from_image"]
    request = ollama.requests[-1]
    assert request["model"] == "test-vision" and request["messages"][0]["images"]
    assert question in request["messages"][0]["content"]


@pytest.mark.parametrize(
    "written, asked_again, shown",
    [
        (["[1] It is 27%."], False, "It is 27%. [1]"),
        (["[27]", "It is 27%."], True, "It is 27%. [1]"),  # The page would hide "[27]"
        (["[1]", "[27%]"], True, "27% [1]"),
        (["It rose to [47%].", "It rose to 47% [1]."], True, "It rose to 47% [1]."),
    ],
)
def test_values_in_brackets_are_not_taken_for_citations(figure_client, ollama, monkeypatch, written, asked_again, shown):
    chart, replies = upload(figure_client, "chart.png", picture()), iter(written)
    prompts = []

    def respond(self, request):
        prompts.append(json.loads(request.content)["messages"][0]["content"])
        return httpx.Response(200, json={"message": {"content": next(replies)}})

    monkeypatch.setattr(FakeOllama, "__call__", respond)
    assert ask(figure_client, "rainfall by month in January", document_id=chart["id"])["answer"] == shown
    assert len(prompts) == 1 + asked_again
    assert ["square brackets" in p for p in prompts] == [True, False][: len(prompts)]


def test_text_questions_do_not_use_the_vision_model(figure_client, ollama):
    upload(figure_client, "chart.png", picture())
    upload(figure_client, "refunds.pdf", pdf_bytes(REFUNDS))
    ask(figure_client, "customers may return purchased items within 30 days")
    assert ollama.requests[-1]["model"] == "test-model"


def test_figure_text_is_used_when_the_vision_model_fails(figure_client, ollama, monkeypatch):
    chart = upload(figure_client, "chart.png", picture())
    respond = FakeOllama.__call__

    def without_vision(self, request):
        if b"test-vision" in request.content:
            return httpx.Response(500, json={"error": "out of memory"})
        return respond(self, request)

    monkeypatch.setattr(FakeOllama, "__call__", without_vision)
    answer = ask(figure_client, "rainfall by month in January", document_id=chart["id"])
    assert answer["mode"] == "written"
    assert "Rainfall by month" in ollama.requests[-1]["messages"][1]["content"]


# ---------------------------------------------------------------------- reranker and T5


class PrefersWord:
    """A reranker that puts passages with one word first."""

    def __init__(self, word):
        self.word, self.scored = word, []

    def score(self, _, passages):
        self.scored += passages
        return [0.9 if self.word in p else 0.1 for p in passages]


class RejectsAll(BaseCRAGEvaluator):
    """Finds nothing relevant, and counts how often each passage is scored."""

    def __init__(self):
        self.scored = []

    def evaluate_candidate(self, query, candidate):
        self.scored.append(candidate.candidate_id)
        return CandidateEvaluation(candidate_id=candidate.candidate_id, relevance_score=0.02, is_relevant=False)


def test_the_reranker_decides_which_source_comes_first(client):
    upload(client, "a.pdf", pdf_bytes("The refund period is thirty days for online orders."))
    upload(client, "b.pdf", pdf_bytes("The refund period is sixty days for shop orders."))
    answerer = QuestionAnswerer(client.app.state.knowledge_base, None, reranker=PrefersWord("sixty"))

    sources = answerer._find_evidence("What is the refund period?", None)["sources"]

    assert [s["document_name"] for s in sources] == ["b.pdf", "a.pdf"]


def test_results_keep_their_order_when_the_reranker_cannot_load(client):
    upload(client, "refunds.pdf", pdf_bytes(REFUNDS))

    class Unavailable:
        def score(self, *_):
            return None

    answerer = QuestionAnswerer(client.app.state.knowledge_base, None, reranker=Unavailable())
    assert answerer._find_evidence("How many days for a refund?", None)["sources"]


def test_a_retry_only_scores_new_passages(client):
    upload(client, "refunds.pdf", pdf_bytes(REFUNDS))
    reranker, evaluator = PrefersWord("refund"), RejectsAll()
    answerer = QuestionAnswerer(client.app.state.knowledge_base, None, reranker=reranker, evaluator=evaluator)

    evidence = answerer._find_evidence("How many days for a refund?", None)

    assert evidence["verdict"] == "incorrect" and evidence["sources"] == []
    assert len(evidence["searches"]) == 3
    assert len(reranker.scored) == len(set(reranker.scored)) == 1
    assert len(evaluator.scored) == 1
