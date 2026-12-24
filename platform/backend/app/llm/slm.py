"""Small language model on localhost (llama.cpp server), used by the local tutor.

It rewrites retrieved course material into an answer; it is never asked about
something the material does not cover. Every failure falls back to the NLP pipeline.
"""
import asyncio
import json
import logging
import os
import re
import time
from collections.abc import AsyncIterator

import httpx

from app.config import settings
from app.rag.retriever import _sanitize_content

logger = logging.getLogger(__name__)

MAX_CONTEXT_CHARS = 900   # Prompt reading dominates latency on two CPU cores
MAX_TOKENS = 320
MAX_WAITING = 2           # One request runs at a time; beyond this, fall back at once
FIRST_TOKEN_TIMEOUT = 60
TOTAL_TIMEOUT = 120

_NOT_COVERED = "教材沒有提到這部分"
SYSTEM = (
    "你是大學「人工智慧概論」的助教，用台灣繁體中文回答初學者。\n"
    "只能根據【教材】回答，不可加入教材沒有的事實、數字或人名。\n"
    "教材不足以回答時，直接說「" + _NOT_COVERED + "」。\n"
    "先用一句話回答，再用最多三個重點說明，總長不超過200字。不要寫程式碼。"
)

_ready = False
_waiting = 0
_lock = asyncio.Lock()


def _url() -> str:
    return (settings.slm_base_url or ("http://127.0.0.1:8081" if settings.slm_server_bin else "")).rstrip("/")


def available() -> bool:
    return _ready and _waiting <= MAX_WAITING


def status() -> dict:
    return {"enabled": bool(_url()), "ready": _ready, "model": settings.slm_model_name}


async def _watch_health() -> None:
    global _ready
    async with httpx.AsyncClient(timeout=5) as client:
        while True:
            try:
                healthy = (await client.get(f"{_url()}/health")).status_code == 200
            except httpx.HTTPError:
                # A busy two-core host can miss a probe; a running answer proves liveness.
                healthy = _ready and _lock.locked()
            if healthy != _ready:
                logger.info("SLM ready=%s model=%s", healthy, settings.slm_model_name)
            _ready = healthy
            await asyncio.sleep(30 if healthy else 3)


async def _run_server() -> None:
    port = _url().rsplit(":", 1)[-1]
    command = [
        settings.slm_server_bin, "-m", settings.slm_model_path, "--host", "127.0.0.1", "--port", port,
        "-t", str(settings.slm_threads), "-c", "4096", "-np", "1",
    ]
    if os.name == "posix":
        command = ["nice", "-n", "10", *command]  # Keep the API responsive during generation
    for attempt in range(5):
        process = await asyncio.create_subprocess_exec(
            *command, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
        try:
            code = await process.wait()
        except asyncio.CancelledError:
            process.terminate()
            await process.wait()
            raise
        logger.warning("SLM server exited code=%s attempt=%d", code, attempt + 1)
        await asyncio.sleep(5 * (attempt + 1))
    logger.error("SLM server disabled after repeated exits")


async def supervise_server() -> None:
    """Start the server if configured and track its health. Never raises to the app."""
    if not _url():
        return
    tasks = [asyncio.create_task(_watch_health())]
    if settings.slm_server_bin and settings.slm_model_path:
        tasks.append(asyncio.create_task(_run_server()))
    try:
        for result in await asyncio.gather(*tasks, return_exceptions=True):
            if isinstance(result, Exception):
                logger.error("SLM supervision stopped: %s", type(result).__name__)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


class Busy(Exception):
    """Too many answers are already queued."""


async def answer(question: str, context: str) -> AsyncIterator[str]:
    """Stream a grounded answer sentence by sentence. Raises if nothing was produced."""
    global _waiting
    payload = {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"【教材】\n{context}\n\n【問題】{question[:300]}"},
        ],
        "temperature": 0.2, "repeat_penalty": 1.1, "max_tokens": MAX_TOKENS, "stream": True, "cache_prompt": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    # Checked again here, with no await before the increment: callers may have
    # awaited retrieval since available() returned True.
    if _waiting > MAX_WAITING:
        raise Busy
    known = f"{question} {context}"
    _waiting += 1
    try:
        async with asyncio.timeout(TOTAL_TIMEOUT), _lock:
            started = time.monotonic()
            buffer, finish, spoke = "", None, False
            timeout = httpx.Timeout(FIRST_TOKEN_TIMEOUT, connect=5)
            async with httpx.AsyncClient(timeout=timeout) as client, client.stream(
                "POST", f"{_url()}/v1/chat/completions", json=payload
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.startswith("data: ") or line == "data: [DONE]":
                        continue
                    choice = json.loads(line[6:])["choices"][0]
                    finish = choice.get("finish_reason") or finish
                    buffer += choice["delta"].get("content") or ""
                    # Whole sentences only, so Simplified-to-Traditional conversion has context.
                    *done, buffer = re.split(r"(?<=[。！？\n])", buffer)
                    for sentence in done:
                        if _unusable(sentence, spoke, known):
                            continue
                        spoke = spoke or bool(sentence.strip())
                        yield _to_traditional(sentence)
            if finish == "length":
                buffer = ""  # Drop a sentence cut off by the length limit
            if buffer.strip() and not _unusable(buffer, spoke, known):
                yield _to_traditional(buffer)
            logger.info("SLM answered in %.1fs finish=%s", time.monotonic() - started, finish)
    finally:
        _waiting -= 1


def _unusable(sentence: str, spoke: bool, known: str) -> bool:
    """Drop invented figures, and "not covered" appended to an answer already given."""
    if spoke and _NOT_COVERED in sentence:
        return True
    # Single digits are list numbers and counts; longer figures must come from the material.
    return any(n not in known for n in re.findall(r"\d+(?:\.\d+)+|\d{2,}", sentence))


# Mainland terms the model uses even when it writes Traditional characters.
_TAIWAN_TERMS = {"魯棒性": "穩健性", "魯棒": "穩健", "數據": "資料", "信息": "資訊", "引數": "參數", "特征": "特徵", "概率": "機率"}


def _to_traditional(text: str) -> str:
    stripped = text.strip()
    if not stripped:
        return text
    converted = _sanitize_content(stripped)
    for source, target in _TAIWAN_TERMS.items():
        converted = converted.replace(source, target)
    converted = re.sub(r"(?<!演)算法", "演算法", converted)
    return text.replace(stripped, converted)
