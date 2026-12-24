"""Course glossary lookup and detection of "what is X" questions.

Entries come from curriculum/week-XX/genai-terms.md, one `## ` section per term.
"""
import re
from dataclasses import dataclass
from functools import lru_cache

from .chunker import CURRICULUM_DIR

GLOSSARY_FILE = "genai-terms.md"
# Student input is unbounded; matching cost must not be.
MAX_MATCH_CHARS = 500
MAX_CLAUSE_CHARS = 100


@dataclass(frozen=True)
class GlossaryEntry:
    week: int
    title: str
    definition: str
    detail: str
    caution: str
    content: str
    patterns: tuple[re.Pattern, ...]


def term_pattern(term: str) -> re.Pattern:
    """Match a term ignoring case and spacing, without matching inside Latin words."""
    body = r"[\s\-、]*".join(re.escape(p) for p in re.split(r"[\s\-]+", term.strip()) if p)
    if re.match(r"[A-Za-z0-9]", term):
        body = r"(?<![A-Za-z0-9])" + body
    if re.search(r"[A-Za-z0-9]$", term):
        body += r"s?(?![A-Za-z0-9])"
    return re.compile(body, re.IGNORECASE)


def _field(section: str, name: str) -> str:
    m = re.search(rf"^\*\*{name}\*\*：(.+)$", section, re.MULTILINE)
    return m.group(1).strip() if m else ""


@lru_cache(maxsize=1)
def load_glossary() -> tuple[GlossaryEntry, ...]:
    entries = []
    for path in sorted(CURRICULUM_DIR.glob(f"week-*/{GLOSSARY_FILE}")):
        week = int(path.parent.name.split("-")[1])
        for section in re.split(r"\n(?=## )", path.read_text(encoding="utf-8"))[1:]:
            title = section.splitlines()[0][3:].strip()
            m = re.match(r"(.+?)（(.+)）$", title)
            names = [m.group(1), *re.split(r"[,、，]\s*", m.group(2))] if m else [title]
            names += _field(section, "又稱／相關詞").split("、")
            entries.append(GlossaryEntry(
                week=week, title=title, definition=_field(section, "定義"),
                detail=_field(section, "說明"), caution=_field(section, "注意"),
                content=section.strip(),
                patterns=tuple(term_pattern(n) for n in dict.fromkeys(names) if len(n.strip()) > 1),
            ))
    return tuple(entries)


def find_terms(text: str, week: int | None = None) -> list[GlossaryEntry]:
    """Entries mentioned in text. The longest match wins where terms overlap."""
    text = text[:MAX_MATCH_CHARS]
    hits = [
        (m.start(), m.end(), entry)
        for entry in load_glossary() for pattern in entry.patterns for m in pattern.finditer(text)
    ]
    hits.sort(key=lambda h: (-(h[1] - h[0]), h[2].week != week, h[0]))
    chosen: list[tuple[int, int, GlossaryEntry]] = []
    for start, end, entry in hits:
        if all(end <= s or start >= e for s, e, _ in chosen):
            chosen.append((start, end, entry))
    chosen.sort(key=lambda h: h[0])
    return list(dict.fromkeys(entry for _, _, entry in chosen))


def first_clause(question: str) -> str:
    """The part naming the term: 「什麼是幻覺？為什麼會發生？」 -> 「什麼是幻覺」"""
    return re.split(r"[？?。！!\n]", question.strip(), maxsplit=1)[0].strip()


_LEAD = re.compile(r"(?:請問|想問|想請問|老師|助教|你好|您好|可以|能不能|請|幫我|[ ,，、：:])+")
_ASK_PREFIX = re.compile(
    r"^(?:什麼是|甚麼是|什麼叫做?|何謂|啥是|解釋(?:一下)?|介紹(?:一下)?|說明(?:一下)?|what(?:'s| is| are)\s|define\s)(.+)$",
    re.IGNORECASE)
_ASK_SUFFIX = re.compile(
    r"^(.+?)(?:到底|究竟)?(?:是什麼|是甚麼|是啥|指的是什麼|是指什麼|代表什麼|什麼意思|的定義|的意思)(?:意思|東西|概念)?.{0,3}$")
_NOT_A_TERM = re.compile(r"^(?:這|那|它|他|她|你|我|本週|今天|以上|上面|上述|剛剛|剛才|第|作業|題目|為什麼|如何|怎麼|this|that|it\b)")


def asked_term(question: str) -> str | None:
    """Return X for "what is X" questions, or None when no specific term is asked about."""
    clause = re.sub(r"\s+", " ", first_clause(question[:MAX_MATCH_CHARS]))
    if len(clause) > MAX_CLAUSE_CHARS:
        return None
    lead = _LEAD.match(clause)
    clause = clause[lead.end():] if lead else clause
    m = _ASK_PREFIX.match(clause) or _ASK_SUFFIX.match(clause)
    if not m:
        return None
    term = re.sub(r"[「」『』\"'“”《》]", "", m.group(1)).strip(" ,，、的")
    term = re.sub(r"(?:是什麼|的意思|的概念|的定義|嗎|呢)$", "", term).strip()
    if not 2 <= len(term) <= 40 or _NOT_A_TERM.match(term):
        return None
    return term
