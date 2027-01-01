"""Measures answers about charts and scanned pages, end to end through the web app's code.

    python evaluation/image_accuracy.py --charts <folder with charts.json> --mode described
    python evaluation/image_accuracy.py --charts <folder with charts.json> --mode words
    python evaluation/image_accuracy.py --scans

Charts: questions people wrote, from ChartQA (https://github.com/vis-nlp/ChartQA, GPL-3.0, so
the images are not stored in this repository). ``charts.json`` is a list of
{"chart": file name, "question": ..., "answer": ...}. Each question is asked about its own chart,
because most only make sense while looking at it ("Which bar is the longest?").

Scans: documents from the SQuAD sample are turned into pictures of pages, uploaded, and the
recognized text is compared with the original.
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation"))

from answer_accuracy import DATASET, REPORTS, declined, normalize  # noqa: E402

NUMBER = re.compile(r"-?\d[\d,]*\.?\d*")


def numbers(text: str) -> list:
    return [float(n.replace(",", "").rstrip(".")) for n in NUMBER.findall(re.sub(r"\[\d+\]", " ", text))]


def matches(reference: str, answer: str) -> bool:
    """Numbers may be 1% off, except years. This only looks for the reference, so read the answers as well."""
    wanted = numbers(reference)
    if wanted and re.fullmatch(r"[\d.,%\s-]+", reference):
        slack = 0 if re.fullmatch(r"(19|20)\d\d", reference.strip()) else abs(wanted[0]) * 0.01
        return any(abs(n - wanted[0]) <= slack for n in numbers(answer))
    return f" {normalize(reference)} " in f" {normalize(answer)} "


def open_library(folder: Path, **settings):
    from app.config import Settings
    from app.services.knowledge_base import KnowledgeBase

    settings = Settings(library_dir=folder.resolve(), **settings)
    library = KnowledgeBase(settings)
    library.start()
    return settings, library


def wait(library) -> None:
    while any(d["status"] in ("queued", "processing") for d in library.list_documents()):
        time.sleep(0.2)


def charts(folder: Path, mode: str, library_root: Path, label: str) -> None:
    from app.services.generator import OllamaGenerator
    from app.services.orchestrator import QuestionAnswerer

    items = json.loads((folder / "charts.json").read_text(encoding="utf-8"))
    settings, library = open_library(library_root / f"charts_{mode}", **({"vision_model": ""} if mode == "words" else {}))
    started = time.perf_counter()
    ids = {}
    for name in dict.fromkeys(i["chart"] for i in items):
        ids[name] = library.add_document(name, (folder / name).read_bytes())["id"]
    wait(library)
    print(f"{len(ids)} charts read in {time.perf_counter() - started:.0f}s")
    status = {d["id"]: d for d in library.list_documents()}

    answerer = QuestionAnswerer(library, OllamaGenerator(settings), settings)
    results = []
    for item in items:
        document = status[ids[item["chart"]]]
        if document["status"] != "ready":
            results.append({**item, "reply": document["error"], "correct": False, "declined": True})
            continue
        reply, notice = "", None
        for event in answerer.answer(item["question"], document["id"]):
            if event["type"] == "token":
                reply += event["text"]
            elif event["type"] == "done":
                notice = event["notice"]
                refused = declined(reply, event["mode"])
        if notice and event["mode"] == "passages":
            raise SystemExit(notice)  # No model at all: nothing to measure
        results.append({**item, "reply": reply, "correct": matches(item["answer"], reply), "declined": refused})
    library.close()

    correct = sum(r["correct"] for r in results)
    report = {
        "mode": mode,
        "questions": len(results),
        "charts": len(ids),
        "correct": correct,
        "declined": sum(r["declined"] and not r["correct"] for r in results),
        "warnings": sorted({d["warning"] for d in status.values() if d["warning"]}),
        "results": results,
    }
    path = REPORTS / f"image_accuracy_{label}_{mode}.json"
    path.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    for r in results:
        print("OK " if r["correct"] else "-- ", r["question"][:80], "|", r["answer"], "|", " ".join(r["reply"].split())[:170])
    print({k: v for k, v in report.items() if k != "results"})


def scans(library_root: Path, count: int = 2) -> None:
    from app.services.document_converter import fitz, write_pdf

    _, library = open_library(library_root / "scans", vision_model="")
    documents = json.loads(DATASET.read_text(encoding="utf-8"))["documents"][:count]
    work = library_root / "scan_files"
    work.mkdir(parents=True, exist_ok=True)
    for document in documents:
        text = work / f"{document['title']}.txt"
        text.write_text("\n\n".join(document["paragraphs"]), encoding="utf-8")
        write_pdf(text, work / "typed.pdf", "scan")
        with fitz.open(work / "typed.pdf") as typed, fitz.open() as scan:
            for page in typed:
                image = page.get_pixmap(dpi=150).tobytes("jpg", jpg_quality=70)
                scan.new_page(width=page.rect.width, height=page.rect.height).insert_image(page.rect, stream=image)
            data = scan.tobytes()
        started = time.perf_counter()
        added = library.add_document(f"{document['title']} scan.pdf", data)
        wait(library)
        done = library.get_document(added["id"])
        original = re.findall(r"\w+", " ".join(document["paragraphs"]).lower())
        read = set()
        for chunk in library.sample([added["id"]], 10_000):
            read.update(re.findall(r"\w+", chunk.text.lower()))
        found = 100 * sum(w in read for w in original) / len(original)
        print(
            f"{document['title']}: {done['status']}, {done['page_count']} pages in "
            f"{time.perf_counter() - started:.0f}s, {found:.1f}% of words recognized. {done['error'] or done['warning'] or ''}"
        )
    library.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--charts", type=Path, help="Folder with charts.json and the chart images")
    parser.add_argument("--mode", choices=["described", "words"], default="described")
    parser.add_argument("--label", default="charts", help="Name for the report file")
    parser.add_argument("--scans", action="store_true")
    parser.add_argument("--library", type=Path, default=ROOT / "data" / "evaluation_library_images")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if args.charts:
        charts(args.charts, args.mode, args.library, args.label)
    if args.scans:
        scans(args.library)
