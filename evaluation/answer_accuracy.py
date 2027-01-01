"""Measures how often the web app answers questions correctly, end to end.

Uses SQuAD 2.0 (https://rajpurkar.github.io/SQuAD-explorer/, CC BY-SA 4.0): questions people
wrote about Wikipedia articles, including ones the articles do not answer. Each article is
uploaded as its own document, and every question is searched across all of them.

    python evaluation/answer_accuracy.py --split tune    # while changing settings or prompts
    python evaluation/answer_accuracy.py --split test    # only to report a result

The two splits share no articles. Scoring uses fixed rules, not a judge model:
  - answerable: correct if the answer contains a reference answer and does not decline
  - unanswerable: correct if the app declines to answer
"""

import argparse
import json
import logging
import random
import re
import string
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DATASET = ROOT / "evaluation" / "data" / "squad_sample.json"
REPORTS = ROOT / "evaluation" / "reports"

TUNE_ARTICLES, TEST_ARTICLES = 5, 10
PARAGRAPHS_PER_ARTICLE = 20
ANSWERABLE, UNANSWERABLE = 7, 3  # Questions per article

DECLINED = re.compile(
    r"(do(es)?n.t|do(es)? not|did(n.t| not)|is(n.t| not)|are(n.t| not)|was(n.t| not)|can(no|.)t|could(n.t| not)|no)\b"
    r"[^.]{0,60}?\b(answer|mention|contain|provide|specif|state|say|information|find|found|include|address|"
    r"discuss|given|indicate|explicit|refer|evidence|determine|describe|available|tell)",
    re.IGNORECASE,
)


def build_dataset(squad_file: Path) -> None:
    """Draw the sample with a fixed seed, so no question is picked by hand."""
    rng = random.Random(2026)
    articles = json.loads(squad_file.read_text(encoding="utf-8"))["data"]
    articles = [a for a in articles if len(a["paragraphs"]) >= PARAGRAPHS_PER_ARTICLE]
    chosen = rng.sample(sorted(articles, key=lambda a: a["title"]), TUNE_ARTICLES + TEST_ARTICLES)
    documents, questions = [], []
    for position, article in enumerate(chosen):
        title = article["title"].replace("_", " ")
        paragraphs = article["paragraphs"][:PARAGRAPHS_PER_ARTICLE]
        documents.append({"title": title, "paragraphs": [p["context"] for p in paragraphs]})
        pool = [(p["context"], q) for p in paragraphs for q in p["qas"]]
        for impossible, count in ((False, ANSWERABLE), (True, UNANSWERABLE)):
            for context, q in rng.sample([x for x in pool if x[1]["is_impossible"] is impossible], count):
                questions.append(
                    {
                        "id": q["id"],
                        "split": "tune" if position < TUNE_ARTICLES else "test",
                        "document": title,
                        "question": q["question"].strip(),
                        "answers": sorted({a["text"] for a in q["answers"]}),
                        "paragraph": context,
                    }
                )
    DATASET.parent.mkdir(exist_ok=True)
    DATASET.write_text(
        json.dumps(
            {"source": "SQuAD 2.0 dev set, CC BY-SA 4.0", "documents": documents, "questions": questions},
            indent=1,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"{len(documents)} documents, {len(questions)} questions -> {DATASET}")


def normalize(text: str) -> str:
    text = re.sub(r"\[\d+\]", " ", text.lower())
    text = "".join(" " if c in string.punctuation + "–—’“”" else c for c in text)
    return " ".join(w for w in text.split() if w not in ("a", "an", "the"))


def declined(answer: str, mode: str) -> bool:
    first_sentence = re.split(r"(?<=[.!?])\s", answer.strip(), maxsplit=1)[0]
    return mode == "no_evidence" or bool(DECLINED.search(first_sentence))


def is_correct(item: dict, answer: str, mode: str) -> bool:
    if not item["answers"]:
        return declined(answer, mode)
    found = any(f" {normalize(a)} " in f" {normalize(answer)} " for a in item["answers"])
    return found and not declined(answer, mode)


def open_library(folder: Path, documents: list):
    from app.config import Settings
    from app.services.knowledge_base import KnowledgeBase

    settings = Settings(library_dir=folder.resolve())
    library = KnowledgeBase(settings)
    library.start()
    for document in documents:
        library.add_document(f"{document['title']}.txt", "\n\n".join(document["paragraphs"]).encode("utf-8"))
    while any(d["status"] in ("queued", "processing") for d in library.list_documents()):
        time.sleep(0.5)
    failed = [d for d in library.list_documents() if d["status"] != "ready"]
    if failed:
        raise SystemExit(f"These documents failed to load: {failed}")
    return settings, library


def run(split: str, folder: Path, label: str, workers: int) -> None:
    from app.services.generator import OllamaGenerator
    from app.services.orchestrator import QuestionAnswerer

    data = json.loads(DATASET.read_text(encoding="utf-8"))
    started = time.perf_counter()
    settings, library = open_library(folder, data["documents"])
    generator = OllamaGenerator(settings)
    problem = generator.check()
    if problem:
        raise SystemExit(problem)
    answerer = QuestionAnswerer(library, generator, settings)
    answerer._find_evidence("warm up", None)
    print(f"Documents ready in {time.perf_counter() - started:.0f}s")

    def ask(item: dict) -> dict:
        answer, evidence, done = "", {}, {}
        for event in answerer.answer(item["question"]):
            if event["type"] == "token":
                answer += event["text"]
            elif event["type"] == "evidence":
                evidence = event
            else:
                done = event
        if done["notice"]:
            raise RuntimeError(done["notice"])  # A broken model must not be scored as a wrong answer
        texts = [normalize(s["text"]) for s in evidence["sources"]]
        paragraph = normalize(item["paragraph"])
        # Chunks and paragraphs do not line up, so look for a chunk sentence in the paragraph.
        reached = any(
            any(f" {normalize(a)} " in f" {t} " for a in item["answers"])
            and any(normalize(s) in paragraph for s in re.split(r"(?<=[.!?])\s", src["text"]) if len(s) > 40)
            for t, src in zip(texts, evidence["sources"])
        )
        return {
            "id": item["id"],
            "document": item["document"],
            "question": item["question"],
            "reference": item["answers"],
            "answer": answer,
            "correct": is_correct(item, answer, done["mode"]),
            "declined": declined(answer, done["mode"]),
            "evidence_found": reached if item["answers"] else None,
            "sources": len(evidence["sources"]),
            "seconds": round(sum(done["seconds"].values()), 2),
        }

    items = [q for q in data["questions"] if q["split"] == split]
    started = time.perf_counter()
    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(ask, items))
    elapsed = time.perf_counter() - started
    library.close()

    def rate(rows, key="correct"):
        return round(100 * sum(bool(r[key]) for r in rows) / len(rows), 1)

    answerable = [r for r in results if r["reference"]]
    unanswerable = [r for r in results if not r["reference"]]
    summary = {
        "label": label,
        "split": split,
        "model": settings.llm_model,
        "questions": len(results),
        "accuracy_percent": rate(results),
        "answerable_percent": rate(answerable),
        "unanswerable_percent": rate(unanswerable),
        "evidence_found_percent": rate(answerable, "evidence_found"),
        "median_seconds": sorted(r["seconds"] for r in results)[len(results) // 2],
    }
    REPORTS.mkdir(exist_ok=True)
    path = REPORTS / f"answer_accuracy_{split}_{label}.json"
    path.write_text(json.dumps({**summary, "results": results}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=1), f"\n{elapsed:.0f}s -> {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["tune", "test"], default="tune")
    parser.add_argument("--label", default="latest", help="Name for the report file")
    parser.add_argument("--library", type=Path, default=ROOT / "data" / "evaluation_library")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--build-from", type=Path, help="Recreate the question sample from SQuAD's dev-v2.0.json")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.WARNING)
    if args.build_from:
        build_dataset(args.build_from)
    else:
        run(args.split, args.library, args.label, args.workers)
