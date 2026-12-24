"""Local NLP provider — no external API needed.

Glossary questions get the curated entry and unknown terms an honest "not covered".
Other questions go to the small language model when it is running (see slm.py) and
otherwise to the 42-layer NLP pipeline. Works offline, zero cost, always available.
"""

import re
import logging
import asyncio
from . import slm
from .base import LLMProvider, LLMMessage, LLMResponse
from .quick_answer import _HIGH_RISK
from app.rag.glossary import GlossaryEntry, asked_term, find_terms, first_clause
from app.rag.retriever import content_words, focus_context, retrieve_context, unknown_term
from app.rag.store import has_index
from app.nlp.pipeline import NLPContext, run_pipeline

logger = logging.getLogger(__name__)

# Lazy-load FULL_PIPELINE to avoid importing all heavy NLP modules at startup
_pipeline = None


def _get_pipeline():
    global _pipeline
    if _pipeline is None:
        logger.info("Loading full 42-layer NLP pipeline (first request)...")
        from app.nlp import FULL_PIPELINE
        _pipeline = FULL_PIPELINE
        logger.info("NLP pipeline loaded (%d layers)", len(_pipeline))
    return _pipeline


_COMPARE = re.compile(r"差別|差異|不同|比較|區別|\bvs\b", re.IGNORECASE)
_QUESTION = re.compile(r"[？?]|什麼|甚麼|如何|怎麼|怎樣|為何|為什麼|差別|差異|比較|嗎|解釋|說明|介紹|哪|what|how|why", re.IGNORECASE)
# The pipeline has dedicated handling for greetings, debugging and for discouraged students.
_PIPELINE_ONLY = re.compile(r"^(?:你好|您好|嗨|哈囉|早安|午安|晚安|謝謝|感謝|hi\b|hello\b)[^，,。]{0,4}$|你是誰|```|Traceback|Error\b|錯誤訊息|報錯|挫折|放棄|焦慮|好難|太難|聽不懂|快崩潰|好累", re.IGNORECASE)


def _source_lines(context: str) -> str:
    sources = list(dict.fromkeys(re.findall(r"\[來源：([^\]]+)\]", context)))[:3]
    return "\n".join(f"- {s.replace(' glossary ', ' 名詞解說 ')}" for s in sources)


def _format_entries(entries: list[GlossaryEntry]) -> str:
    parts = [
        f"**{e.title}**\n\n{e.definition}\n\n- **說明**：{e.detail}\n- **注意**：{e.caution}"
        for e in entries
    ]
    closing = "試著用自己的話說出它們的差別。" if len(entries) > 1 else "你能用自己的話，或舉一個生活中的例子說明它嗎？"
    sources = "\n".join(f"- 第{e.week}週 名詞解說 — {e.title}" for e in entries)
    return "\n\n".join(parts) + f"\n\n**想一想**：{closing}\n\n**參考來源：**\n{sources}"


def _direct_answer(question: str, week: int) -> str | None:
    """Answer without any model: curated glossary entries, or an honest "not covered"."""
    entries = find_terms(question, week)
    if asked_term(question):
        entries = find_terms(first_clause(question), week) or entries
    if entries and len(entries) <= 3:
        bare = re.sub(r"[\s？?。！!「」]", "", question)
        only_term = len(entries) == 1 and any(p.fullmatch(bare) for p in entries[0].patterns)
        if only_term or asked_term(question) or (len(entries) > 1 and _COMPARE.search(question)):
            return _format_entries(entries)
    term = unknown_term(question, week)
    if term:
        return (
            f"課程教材裡沒有找到「{term}」的說明，我不想用不相關的內容回答你。\n\n"
            "你可以：\n- 檢查名詞的拼字，或改用中文／英文全名再問一次\n"
            "- 告訴我你在哪裡看到它，或它和本週哪個主題有關\n- 詢問授課老師，或查閱可靠的外部資料"
        )
    return None


_FOLLOW_UP = re.compile(r"^(?:那|它|這|還有|所以|然後|再)")

_OFF_TOPIC = (
    "我在課程教材裡找不到足夠的內容來回答這個問題，所以不想隨便猜測。\n\n"
    "你可以換個說法、寫出相關的名詞，或直接詢問授課老師。"
)


def _with_history(messages: list[LLMMessage]) -> str:
    """The question, with the previous one added when it only makes sense as a follow-up."""
    asked = [m.content for m in messages if m.role == "user"]
    if len(asked) > 1 and _FOLLOW_UP.match(asked[-1].strip()):
        return f"{asked[-2][:150]} {asked[-1]}"
    return asked[-1] if asked else ""


def _week_of(system: str) -> int:
    m = re.search(r"週次[：:]\s*(\d+)", system)
    return int(m.group(1)) if m else 1


def _is_homework(system: str) -> bool:
    return "作業模式" in system or "作業" in system[:100]


class LocalProvider(LLMProvider):
    """Local NLP provider using full 42-layer pipeline. No API needed."""

    def __init__(self):
        self.model_name = "local-nlp-v3"

    async def chat(self, messages: list[LLMMessage], system: str = "") -> LLMResponse:
        content = "".join([chunk async for chunk in self.stream(messages, system)])
        return LLMResponse(content=content, model=self.model_name)

    async def stream(self, messages: list[LLMMessage], system: str = ""):
        """Direct answer, else the small language model, else the NLP pipeline."""
        question = next((m.content for m in reversed(messages) if m.role == "user"), "")
        week = _week_of(system)
        response_text = None
        if question and not _is_homework(system) and not _HIGH_RISK.search(question) \
                and not _PIPELINE_ONLY.search(question):
            response_text = await asyncio.to_thread(_direct_answer, question, week)
            if response_text is None and slm.available() and _QUESTION.search(question):
                query = _with_history(messages)
                context = await asyncio.to_thread(retrieve_context, query, week, 4)
                focused = focus_context(query, context, slm.MAX_CONTEXT_CHARS)
                produced = False
                if not focused and content_words(query) and has_index():
                    response_text = _OFF_TOPIC
                if focused:
                    try:
                        async for sentence in slm.answer(query, focused):
                            produced = produced or bool(sentence.strip())
                            yield sentence
                    except Exception as exc:
                        logger.warning("SLM answer failed: %s", type(exc).__name__)
                        if produced:
                            yield "\n\n（回答中斷，請再問一次。）"
                if produced:
                    yield (
                        "\n\n**參考來源：**\n" + _source_lines(context)
                        + "\n\n*由小型語言模型依課程教材整理，可能有誤，請對照講義。*"
                    )
                    return
        if response_text is None:
            response_text = await asyncio.to_thread(self._generate, messages, system)
        # Split at sentence boundaries for natural streaming
        chunks = re.split(r"(?<=[。！？\n])", response_text)
        for chunk in chunks:
            if chunk:
                yield chunk

    def _generate(self, messages: list[LLMMessage], system: str) -> str:
        # Get latest user message
        user_msg = ""
        for m in reversed(messages):
            if m.role == "user":
                user_msg = m.content
                break

        if not user_msg:
            return "請輸入你的問題，我會根據課程教材幫你找到答案。"

        # Extract week from system prompt
        week = _week_of(system)

        # Extract topic
        topic = ""
        topic_match = re.search(r"主題[：:]\s*(.+)", system)
        if topic_match:
            topic = topic_match.group(1).strip()

        # Determine if homework mode
        is_homework = _is_homework(system)

        # Build conversation history
        history = [{"role": m.role, "content": m.content} for m in messages]

        # Run the FULL 42-layer NLP pipeline
        ctx = NLPContext(
            user_message=user_msg,
            conversation_history=history,
            week=week,
            topic=topic,
            is_homework=is_homework,
        )
        ctx = run_pipeline(ctx, _get_pipeline())

        logger.info(
            "NLP pipeline: %d layers in %.0fms | intent=%s emotion=%s level=%s",
            len(ctx.layers_executed), ctx.total_processing_ms,
            ctx.intent, ctx.emotion, ctx.student_level,
        )

        return ctx.response
