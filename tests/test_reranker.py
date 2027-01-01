"""Tests for the BGE reranker. The model is replaced by a fake that counts shared words."""

import sentence_transformers

from app.retrieval.reranker import BGEReranker


class SharedWords:
    loaded = 0

    def __init__(self, *_, **__):
        type(self).loaded += 1

    def predict(self, pairs, **_):
        return [len(set(q.lower().split()) & set(p.lower().split())) / len(q.split()) for q, p in pairs]


def test_scores_each_passage_and_loads_the_model_once(monkeypatch):
    monkeypatch.setattr(sentence_transformers, "CrossEncoder", SharedWords)
    monkeypatch.setattr(SharedWords, "loaded", 0)
    reranker = BGEReranker("fake")

    first = reranker.score("refund period", ["the office opens at nine", "the refund period is 30 days"])
    reranker.score("refund period", ["another passage"])

    assert first == [0.0, 1.0]
    assert SharedWords.loaded == 1


def test_no_passages_need_no_model():
    assert BGEReranker("fake").score("anything", []) == []


def test_a_model_that_cannot_load_is_tried_once_and_gives_no_scores(monkeypatch):
    attempts = []

    def broken(*_, **__):
        attempts.append(1)
        raise OSError("not downloaded")

    monkeypatch.setattr(sentence_transformers, "CrossEncoder", broken)
    reranker = BGEReranker("missing")

    assert reranker.score("question", ["passage"]) is None
    assert reranker.score("question", ["passage"]) is None
    assert len(attempts) == 1
