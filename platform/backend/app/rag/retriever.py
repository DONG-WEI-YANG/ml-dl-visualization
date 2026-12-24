"""High-level retriever: combines FTS search with week-based context."""

import re

from .glossary import asked_term, find_terms
from .store import has_index, search_fts, search_term, get_chunks_by_week

MAX_CONTEXT_CHARS = 4000  # Limit injected context size

# ── Content sanitization ──

try:
    from opencc import OpenCC
    _retriever_occ = OpenCC("s2twp")
except ImportError:
    _retriever_occ = None

# Simplified-only characters (safety net)
_SIMPLIFIED_RE = re.compile(
    r"[么个们仅从仓优伤体佣债倾储儿关兴养减几凤则创办务动劳势单卫发变叹响哑团园圆坏块场壮声处备够头夸奋奖妇妈学宁宝实审宽将对导专岁岗岛帅师帮干并广庆库应废开异弃张弹归当录忆志忧怀态总恋惊惧愿懒戏户扑执扩扫扬扰护报拟拥拨择挡挤挥捞损换据搅携摄撑操收斗断无时显晓暂术机杀杂权条来杨极构枪档梦检样桥欢歼毁毕氢汇汉汤沟济涌温湿滚满灭灯灵烂烧热爱牍状独狭狱猎献环现电疗盐监盖盘矫矿硕础确码祝种稳窃窍竞笔笼简粮纠纤纪纯纸纺线练组细经绘结绝给统继绩绪续维综绿编缘缝缩网罗翘耸职联聪肤肠脑腾艰艺节荣获蓝虏虑虽蛮装观览觉规视证评词译试诗话说请读课调谅谢赁资赋赌赏赔赖赚赛赞趋跃踪轨轩轮软轴轻载辅辆辈辉辑输辩边达迁过运近还这进远连迟适选递通遗邻郁释里钉钟钢钱铁银铜铝链锁错锡键锤长门闭问闲间闷闻阀阅阔阳阴阵阶阻际陆陈险随隐难雾静韩顶顿预领频颜风饭饮饰饱馆驰驱验骗鱼鲜鸟鸡鸣鹰龙龟]"
)

# Wikipedia garbage indicators
_GARBAGE_INDICATORS = [
    "簡繁重定向", "本重定向用來", "請勿使用管道連結",
    "消歧義", "消歧义", "本條目存在以下問題",
    "Template:", "分類:", "|stub",
]

# LaTeX artifact patterns
_LATEX_CLEANUP = re.compile(
    r"\\(?:displaystyle|alpha|beta|gamma|delta|sigma|theta|lambda|nabla|partial|"
    r"hat|vec|frac|sqrt|sum|prod|int|lim|log|exp|sin|cos|tan|"
    r"mathbb|mathrm|mathbf|mathcal|operatorname|left|right|cdot|times|"
    r"leq|geq|neq|approx|equiv|infty|forall|exists|in|subset|cup|cap)(?=\W|$)"
)


def _has_simplified(text: str) -> bool:
    """Check if text contains Simplified-only characters (needs conversion)."""
    return bool(_SIMPLIFIED_RE.search(text))


def _sanitize_content(text: str) -> str:
    """Clean retrieved content: fix encoding, strip Simplified, remove LaTeX artifacts."""
    # 1. Convert Simplified → Traditional ONLY if Simplified chars detected
    #    (avoids double-conversion like 演算法→演演算法)
    if _retriever_occ is not None and _has_simplified(text):
        try:
            text = _retriever_occ.convert(text)
        except Exception:
            pass

    # 2. Strip any remaining Simplified-only characters
    text = _SIMPLIFIED_RE.sub("", text)

    # 3. Clean LaTeX artifacts — comprehensive patterns
    #    Remove $...$ and $$...$$ inline/block math
    text = re.sub(r"\$\$[^$]+\$\$", "", text)
    text = re.sub(r"\$[^$]+\$", "", text)
    #    Remove \command patterns
    text = _LATEX_CLEANUP.sub("", text)
    text = re.sub(r"\\[a-zA-Z]+", "", text)  # Any remaining \commands
    #    Remove braces, carets, underscores from math notation
    text = re.sub(r"[{}]", "", text)
    text = re.sub(r"\s*[\^_]\s*", " ", text)
    #    Remove orphaned math symbols and fragments
    text = re.sub(r"[∑∏∫∂∇∈∉⊂⊃∪∩≤≥≠≈≡∞∀∃⟨⟩]", "", text)
    #    Remove lines that are mostly symbols/numbers (math fragments)
    text = re.sub(r"^[\s\d\.\,\;\:\(\)\[\]\|×→←↔≤≥=+\-*/^_]+$", "", text, flags=re.MULTILINE)

    # 4. Remove Unicode surrogates (invalid chars that crash JSON encoding)
    text = text.encode("utf-8", errors="surrogatepass").decode("utf-8", errors="replace")

    # 5. Collapse whitespace
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"  +", " ", text)

    return text.strip()


def _is_garbage(text: str) -> bool:
    """Check if content is Wikipedia garbage (redirect, disambiguation, etc.)."""
    for indicator in _GARBAGE_INDICATORS:
        if indicator in text:
            return True
    # Too short
    if len(text.strip()) < 30:
        return True
    return False


def unknown_term(question: str, week: int | None = None) -> str | None:
    """The term asked about, if neither the glossary nor any indexed material mentions it."""
    term = asked_term(question)
    if term is None or find_terms(question, week):
        return None
    if not has_index():
        return None  # Still indexing after startup: absence proves nothing yet
    return None if any(search_term(p, top_k=1) for p in _term_parts(term)) else term


def _term_parts(term: str) -> list[str]:
    """The term, then its parts: 「過擬合的原因」 is covered when 「過擬合」 is.

    A Latin name stands for the whole phrase, so 「Mamba 架構」 is not covered by 「架構」.
    """
    latin = re.findall(r"[A-Za-z][A-Za-z0-9\-]+", term)
    parts = latin or [p for p in re.split(r"的|和|與|跟|及|、", term) if len(p) > 1]
    return list(dict.fromkeys([term, *parts]))


def _find_chunks(query: str, week: int, top_k: int) -> list[dict]:
    """Chunks for a query. When it names a term, only chunks that mention the term."""
    entries = find_terms(query, week)
    term = asked_term(query)
    if not entries and term is None:
        results = search_fts(query, week=week, top_k=top_k)
        # If fewer than 2 results from current week, broaden search
        if len(results) < 2:
            seen_ids = {r["id"] for r in results}
            results += [r for r in search_fts(query, week=None, top_k=top_k) if r["id"] not in seen_ids]
        return results[:top_k]

    if entries:
        wanted = [m.group(0) for e in entries for m in [next(filter(None, (p.search(query) for p in e.patterns)))]]
    else:
        wanted = _term_parts(term)
    results = [
        {"id": f"glossary:{e.title}", "content": e.content, "week": e.week, "file_type": "glossary", "title": e.title}
        for e in entries
    ]
    seen = {r["title"] for r in results}
    for text in wanted:
        found = search_term(text, week, top_k) + search_term(text, None, top_k)
        # A section titled after the term explains it; other chunks only mention it.
        found.sort(key=lambda r: text.lower() not in r["title"].lower())
        for r in found:
            if r["title"] not in seen:
                seen.add(r["title"])
                results.append(r)
        if results and not entries:
            break
    return results[:max(top_k, len(entries))]


def retrieve_context(query: str, week: int, top_k: int = 5) -> str:
    """Retrieve relevant curriculum content for a student query.

    Strategy:
    1. Questions naming a term use the glossary and chunks that mention the term
    2. Otherwise search FTS in the current week, then across all weeks
    3. Sanitize content (fix Simplified Chinese, remove LaTeX, filter garbage)
    4. Build a formatted context string for the LLM
    """
    results = _find_chunks(query, week, top_k)
    if not results:
        return ""

    # Filter and sanitize results
    clean_results = []
    for r in results:
        content = _sanitize_content(r["content"])
        if _is_garbage(content):
            continue
        if len(content.strip()) < 30:
            continue
        r = dict(r)
        r["content"] = content
        clean_results.append(r)

    if not clean_results:
        return ""

    # Re-rank by file_type priority: glossary > lecture > slides > assignment > web
    _FILE_TYPE_PRIORITY = {
        "glossary": -1, "lecture": 0, "slides": 1, "syllabus": 2,
        "assignment": 3, "web-zh": 4, "web-en": 5,
    }
    clean_results.sort(key=lambda r: _FILE_TYPE_PRIORITY.get(r["file_type"], 9))

    # Build context string
    parts = []
    total_chars = 0
    for r in clean_results:
        entry = f"[來源：第{r['week']}週 {r['file_type']} — {r['title']}]\n{r['content']}"
        if total_chars + len(entry) > MAX_CONTEXT_CHARS:
            break
        parts.append(entry)
        total_chars += len(entry)

    return "\n\n---\n\n".join(parts)


_FILLER = frozenset(
    "什麼 甚麼 如何 怎麼 怎樣 為何 為什麼 一個 可以 應該 需要 使用 請問 解釋 說明 介紹 比較 差別 差異 不同 "
    "方法 原因 時候 哪些 這個 那個 這些 那些 我們 你們 他們 自己 the what how why is are and for with does".split())


def content_words(question: str) -> list[str]:
    """Meaningful words of a question, without question words and filler."""
    import jieba
    return list(dict.fromkeys(
        w for w in (t.strip().lower() for t in jieba.cut(question[:500]))
        if len(w) > 1 and re.search(r"[a-z\u4e00-\u9fff]", w) and w not in _FILLER))


def focus_context(question: str, context: str, limit: int) -> str:
    """The paragraphs of a context that best match a question, or "" if it is off topic."""
    words = content_words(question)
    lowered = context.lower()
    if not words or sum(w in lowered for w in words) < 0.5 * len(words):
        return ""
    text = re.sub(r"```.*?(?:```|$)", "", context, flags=re.DOTALL)
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip() and p.strip() != "---"]
    ranked = sorted(range(len(paragraphs)),
                    key=lambda i: (-sum(w in paragraphs[i].lower() for w in words), i))
    chosen, used = [], 0
    for i in ranked:
        if used + len(paragraphs[i]) <= limit:
            chosen.append(i)
            used += len(paragraphs[i])
    return "\n\n".join(paragraphs[i] for i in sorted(chosen))


def get_week_summary(week: int) -> str:
    """Get a summary of all content for a specific week."""
    chunks = get_chunks_by_week(week)
    if not chunks:
        return ""

    # Take first chunk from each file type (usually the heading/intro)
    seen_types = set()
    parts = []
    for c in chunks:
        ft = c["file_type"]
        if ft not in seen_types:
            seen_types.add(ft)
            # Take first 500 chars as summary
            parts.append(f"[{ft}] {c['content'][:500]}")
    return "\n\n".join(parts)
