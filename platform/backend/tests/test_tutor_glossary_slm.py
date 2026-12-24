"""The local tutor: curated terms, honest "not covered", and the small model with fallback."""
import json
import re
import time
from pathlib import Path

import httpx
import pytest

from app.llm import local_provider, slm
from app.llm.base import LLMMessage
from app.llm.local_provider import LocalProvider
from app.llm.quick_answer import build_quick_answer
from app.rag import retriever
from app.rag.glossary import asked_term, find_terms, load_glossary

SYSTEM = "## 當前週次：14\n## 當前主題：訓練技巧"


@pytest.fixture
def indexed_db(tmp_path, monkeypatch):
    import app.db as db_module
    from app.rag.chunker import load_curriculum_chunks
    from app.rag.store import ingest_chunks, init_rag_tables
    monkeypatch.setattr(db_module, "DB_PATH", tmp_path / "rag.db")
    init_rag_tables()
    ingest_chunks(load_curriculum_chunks())


async def ask(question, system=SYSTEM):
    return (await LocalProvider().chat([LLMMessage(role="user", content=question)], system)).content


def test_every_entry_is_complete_and_findable_by_its_title():
    entries = load_glossary()
    assert {e.week for e in entries} == set(range(9, 19))
    for e in entries:
        assert e.definition and e.detail and e.caution, e.title
        assert e in find_terms(e.title, e.week), e.title


def test_quoted_terms_in_genai_quiz_are_in_the_glossary():
    seed = json.loads((Path(__file__).parents[1] / "app/quiz/seed_v1.json").read_text(encoding="utf-8"))
    for q in seed["questions"]:
        if q["category"] == "genai" and "「" in q["question"]:
            quoted = re.search("「(.+?)」", q["question"]).group(1)
            assert find_terms(quoted, q["week"]), quoted


@pytest.mark.parametrize("question, term", [
    ("什麼是 LoRA？", "LoRA"), ("請問GAN是什麼", "GAN"), ("RLHF 是什麼意思？", "RLHF"),
    ("什麼是幻覺？為什麼會發生？", "幻覺"), ("這是什麼意思？", None), ("如何避免過擬合？", None),
    ("為什麼要正規化？", None), ("謝謝", None),
])
def test_asked_term(question, term):
    assert asked_term(question) == term


def test_term_matching_respects_word_boundaries_and_longest_match():
    assert find_terms("organic food") == []
    assert [e.title for e in find_terms("system prompt 是什麼")] == ["系統提示（System Prompt）"]
    assert find_terms("kvcache") == find_terms("KV Cache")


def test_unknown_term_needs_an_index(tmp_path, monkeypatch):
    import app.db as db_module
    from app.rag.store import init_rag_tables
    monkeypatch.setattr(db_module, "DB_PATH", tmp_path / "empty.db")
    init_rag_tables()
    assert retriever.unknown_term("量子糾纏是什麼？") is None


def test_unknown_term_with_index(indexed_db):
    assert retriever.unknown_term("量子糾纏是什麼？") == "量子糾纏"
    for known in ("反向傳播是什麼？", "過度擬合是什麼", "ReLU 是什麼", "過擬合的原因是什麼", "GAN 是什麼"):
        assert retriever.unknown_term(known) is None, known
    assert retriever.retrieve_context("量子糾纏是什麼？", 14) == ""


def test_term_defined_in_another_week_is_retrieved(indexed_db):
    context = retriever.retrieve_context("反向傳播是什麼？", 3)
    assert "反向傳播" in context


@pytest.mark.asyncio
async def test_glossary_and_unknown_answers_never_use_a_model(indexed_db, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("model used")
    monkeypatch.setattr(slm, "answer", forbidden)
    monkeypatch.setattr(slm, "available", lambda: True)
    monkeypatch.setattr(LocalProvider, "_generate", forbidden)
    lora = await ask("LoRA 是什麼？")
    assert "低秩" in lora and "第14週 名詞解說" in lora
    both = await ask("LoRA 和 RLHF 有什麼差別？")
    assert "低秩" in both and "人類" in both
    unknown = await ask("量子糾纏是什麼？")
    assert "沒有找到「量子糾纏」" in unknown
    assert build_quick_answer("量子糾纏是什麼？", 14, "訓練") is None
    assert "低秩" in build_quick_answer("LoRA 是什麼？", 14, "訓練")


@pytest.mark.asyncio
async def test_slm_answers_other_questions_with_sources(indexed_db, monkeypatch):
    seen = {}

    async def fake(question, context):
        seen["context"] = context
        yield "可以使用早停。"
    monkeypatch.setattr(slm, "answer", fake)
    monkeypatch.setattr(slm, "available", lambda: True)
    reply = await ask("如何用早停避免過擬合？")
    assert reply.startswith("可以使用早停。")
    assert "參考來源" in reply and "小型語言模型" in reply
    assert seen["context"]


@pytest.mark.asyncio
@pytest.mark.parametrize("question, system", [
    ("如何用早停避免過擬合？", SYSTEM + "\n## 作業模式規則"),
    ("我好挫折，怎麼辦？", SYSTEM),
    ("為什麼會出現 ValueError: shapes not aligned？", SYSTEM),
    ("我胸痛該吃什麼藥？", SYSTEM),
    ("你好嗎？", SYSTEM),
])
async def test_homework_emotion_debugging_and_risk_stay_on_the_pipeline(monkeypatch, question, system):
    monkeypatch.setattr(slm, "available", lambda: True)
    monkeypatch.setattr(slm, "answer", lambda *a: pytest.fail("SLM used"))
    monkeypatch.setattr(LocalProvider, "_generate", lambda *a: "pipeline")
    assert await ask(question, system) == "pipeline"


@pytest.mark.asyncio
async def test_slm_failure_falls_back_or_marks_interruption(indexed_db, monkeypatch):
    async def fails(question, context):
        raise httpx.ConnectError("down")
        yield

    async def breaks(question, context):
        yield "第一句。"
        raise TimeoutError
    monkeypatch.setattr(slm, "available", lambda: True)
    monkeypatch.setattr(LocalProvider, "_generate", lambda *a: "pipeline")
    monkeypatch.setattr(slm, "answer", fails)
    assert await ask("如何用早停避免過擬合？") == "pipeline"
    monkeypatch.setattr(slm, "answer", breaks)
    interrupted = await ask("如何用早停避免過擬合？")
    assert interrupted.startswith("第一句。") and "回答中斷" in interrupted


@pytest.mark.asyncio
async def test_slm_client_streams_sentences_and_drops_a_truncated_one(monkeypatch):
    def handler(request):
        body = json.loads(request.content)
        assert "【教材】" in body["messages"][1]["content"]
        parts = [("模型会学", None), ("习规律。还没", None), ("說完", "length")]
        lines = [f"data: {json.dumps({'choices': [{'delta': {'content': t}, 'finish_reason': f}]})}\n\n" for t, f in parts]
        return httpx.Response(200, text="".join(lines) + "data: [DONE]\n\n")
    client = httpx.AsyncClient
    monkeypatch.setattr(slm.httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(handler), **kw))
    monkeypatch.setattr(slm.settings, "slm_base_url", "http://slm.test")
    out = [s async for s in slm.answer("為什麼？", "教材內容")]
    assert len(out) == 1 and "模型會學習規律" in out[0]
    assert slm._waiting == 0


@pytest.mark.asyncio
async def test_off_topic_question_is_declined_and_follow_up_keeps_its_subject(indexed_db, monkeypatch):
    seen = []

    async def fake(question, context):
        seen.append((question, context))
        yield "答案。"
    monkeypatch.setattr(slm, "answer", fake)
    monkeypatch.setattr(slm, "available", lambda: True)
    assert "找不到足夠的內容" in await ask("如何訓練出一個免費的火箭？")
    assert seen == []
    messages = [LLMMessage(role="user", content=t) for t in ("早停是什麼？", "那它有什麼缺點嗎？")]
    await LocalProvider().chat(messages, SYSTEM)
    assert "早停" in seen[0][0] and "早停" in seen[0][1]
    assert len(seen[0][1]) <= slm.MAX_CONTEXT_CHARS + 50


def test_invented_figures_and_contradictory_endings_are_dropped():
    known = "k = 5 時準確率為 85%，學習率 0.01"
    assert slm._unusable("整體正確率有 90%。", True, known)
    assert slm._unusable("建議設為 0.05。", True, known)
    assert not slm._unusable("1. 準確率為 85%，學習率 0.01。", True, known)
    assert slm._unusable("教材沒有提到這部分。", True, known)
    assert not slm._unusable("教材沒有提到這部分。", False, known)


@pytest.mark.parametrize("text", [
    "請問 " * 50_000, "請" * 100_000 + "x", " " * 100_000 + "x", "什麼是" + "a " * 50_000, "LoRA " * 50_000,
    "a 是什麼" * 30_000,
], ids=["lead-spaces", "lead-repeat", "spaces", "prefix", "terms", "suffix"])
def test_matching_cost_is_bounded_for_huge_input(text):
    started = time.perf_counter()
    asked_term(text)
    find_terms(text)
    assert time.perf_counter() - started < 1


@pytest.mark.asyncio
async def test_queue_limit_is_enforced_when_the_answer_starts(monkeypatch):
    monkeypatch.setattr(slm, "_waiting", slm.MAX_WAITING + 1)
    with pytest.raises(slm.Busy):
        async for _ in slm.answer("為什麼？", "教材"):
            pass
    assert slm._waiting == slm.MAX_WAITING + 1


def test_slm_is_disabled_by_default():
    assert slm.status() == {"enabled": False, "ready": False, "model": ""}
    assert not slm.available()
