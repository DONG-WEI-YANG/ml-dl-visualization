"""Platform satisfaction survey (curriculum/assessment/satisfaction-survey.md).

The questionnaire promises anonymity, so storage is split in two:
- survey_submissions records only *that* a user answered a phase (prevents duplicates);
- survey_responses stores the answers with semester/class but no user id, and only the
  submission date (not time) so rows cannot be re-linked by timestamp.
"""
from __future__ import annotations

import json
import re
from datetime import date
from functools import lru_cache
from statistics import mean, pstdev
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from app.api.curriculum_routes import CURRICULUM_DIR
from app.auth.dependencies import get_current_user, require_teacher_or_admin
from app.db import db_connection

router = APIRouter(prefix="/api/survey", tags=["survey"])

SURVEY_FILE = "satisfaction-survey.md"
PHASES = {"midterm": "期中（第 9 週後）", "final": "期末（第 18 週後）"}
SECTION_LABELS = {"CC": "課程內容", "PX": "平台使用體驗", "AI": "AI 助教", "OQ": "開放性問題"}
OPEN_MAX_CHARS = 1000
# Below this many respondents, item statistics and open answers are withheld.
MIN_GROUP_SIZE = 5
_ITEM_RE = re.compile(r"^### ((CC|PX|AI|OQ)-\d+)\.\s*(.+)$")


@lru_cache(maxsize=1)
def load_items() -> tuple[dict, ...]:
    """Parse items from the survey markdown so the document stays the single source."""
    path = CURRICULUM_DIR / "assessment" / SURVEY_FILE
    lines = path.read_text(encoding="utf-8").splitlines()
    items = []
    for i, line in enumerate(lines):
        m = _ITEM_RE.match(line.strip())
        if not m:
            continue
        item_id, section, text = m.group(1), m.group(2), m.group(3).strip()
        english = lines[i + 1].strip() if i + 1 < len(lines) else ""
        items.append({
            "id": item_id,
            "section": section,
            "section_label": SECTION_LABELS[section],
            "text": text,
            "text_en": english if english and not english.startswith(("|", "#", ">")) else "",
            "type": "open" if section == "OQ" else "likert",
        })
    if not any(it["type"] == "likert" for it in items):
        raise RuntimeError("Survey markdown has no Likert items")
    return tuple(items)


class SurveySubmission(BaseModel):
    phase: Literal["midterm", "final"]
    likert: dict[str, int]
    open: dict[str, str] = Field(default_factory=dict)


def _student_term(conn, user: dict) -> tuple[str, str]:
    row = conn.execute(
        "SELECT semester, class_name FROM users WHERE id = ?", (user["id"],)
    ).fetchone()
    return (row["semester"] or "", row["class_name"] or "") if row else ("", "")


@router.get("")
def get_survey(user: dict = Depends(get_current_user)):
    items = load_items()
    with db_connection() as conn:
        semester, _ = _student_term(conn, user)
        done = {
            r["phase"] for r in conn.execute(
                "SELECT phase FROM survey_submissions WHERE user_id = ? AND semester = ?",
                (user["id"], semester),
            )
        }
    return {
        "survey_id": "MLDL-SAT-001",
        "semester": semester,
        "phases": [{"key": k, "label": v, "submitted": k in done} for k, v in PHASES.items()],
        "scale": {"min": 1, "max": 5, "labels": ["非常不同意", "不同意", "普通", "同意", "非常同意"]},
        "items": list(items),
        "can_submit": user["role"] == "student",
    }


@router.post("")
def submit_survey(body: SurveySubmission, user: dict = Depends(get_current_user)):
    if user["role"] != "student":
        raise HTTPException(403, "問卷僅供學生填寫")
    items = load_items()
    likert_ids = {it["id"] for it in items if it["type"] == "likert"}
    open_ids = {it["id"] for it in items if it["type"] == "open"}
    if set(body.likert) != likert_ids:
        raise HTTPException(422, "請完成所有量表題")
    if any(type(v) is not int or not 1 <= v <= 5 for v in body.likert.values()):
        raise HTTPException(422, "量表分數須為 1～5")
    if not set(body.open) <= open_ids:
        raise HTTPException(422, "未知的開放題")
    answers_open = {k: v.strip() for k, v in body.open.items() if v and v.strip()}
    if any(len(v) > OPEN_MAX_CHARS for v in answers_open.values()):
        raise HTTPException(422, f"開放題每題最多 {OPEN_MAX_CHARS} 字")

    with db_connection() as conn:
        semester, class_name = _student_term(conn, user)
        cur = conn.execute(
            "INSERT OR IGNORE INTO survey_submissions (user_id, semester, phase) VALUES (?, ?, ?)",
            (user["id"], semester, body.phase),
        )
        if cur.rowcount == 0:
            raise HTTPException(409, "本學期此階段問卷已填寫過")
        conn.execute(
            "INSERT INTO survey_responses (semester, class_name, phase, answers, submitted_on) "
            "VALUES (?, ?, ?, ?, ?)",
            (semester, class_name, body.phase,
             json.dumps({"likert": body.likert, "open": answers_open}, ensure_ascii=False),
             date.today().isoformat()),
        )
        conn.commit()
    return {"ok": True, "phase": body.phase}


@router.get("/summary")
def survey_summary(
    semester: str | None = Query(None),
    class_name: str | None = Query(None),
    phase: Literal["midterm", "final"] | None = Query(None),
    staff: dict = Depends(require_teacher_or_admin),
):
    items = load_items()
    where, params = [], []
    for col, val in (("semester", semester), ("class_name", class_name), ("phase", phase)):
        if val:
            where.append(f"r.{col} = ?")
            params.append(val)
    e_where, e_params = ["u.deleted_at IS NULL"], []
    if semester:
        e_where.append("e.semester = ?"); e_params.append(semester)
    if class_name:
        e_where.append("e.class_name = ?"); e_params.append(class_name)
    if staff["role"] == "teacher":
        # Same scope as analytics: teachers only see the semester/class groups of
        # students assigned to them. Responses carry no user id, so scope by group.
        where.append(
            "EXISTS (SELECT 1 FROM teacher_students ts JOIN enrollments e "
            "ON e.student_id = ts.student_id WHERE ts.teacher_id = ? "
            "AND e.semester = r.semester AND e.class_name = r.class_name)"
        )
        params.append(staff["id"])
        e_where.append(
            "EXISTS (SELECT 1 FROM teacher_students ts WHERE ts.student_id = e.student_id AND ts.teacher_id = ?)"
        )
        e_params.append(staff["id"])
    clause = f"WHERE {' AND '.join(where)}" if where else ""
    with db_connection() as conn:
        rows = conn.execute(
            f"SELECT r.semester, r.class_name, r.phase, r.answers FROM survey_responses r {clause} "
            "ORDER BY RANDOM()", params
        ).fetchall()
        # Response-rate denominator: enrolled students for the same filter and scope.
        enrolled = conn.execute(
            "SELECT COUNT(DISTINCT e.student_id) FROM enrollments e JOIN users u ON u.id = e.student_id "
            f"WHERE {' AND '.join(e_where)}", e_params,
        ).fetchone()[0]

    # Anonymity threshold per (semester, class, phase) group. Within a group each
    # student answers at most once, so rows are distinct people. Groups below the
    # threshold are left out of every aggregate: otherwise comparing two filters
    # (whole semester vs. one class) would expose a small class by subtraction.
    groups: dict[tuple[str, str, str], list] = {}
    for r in rows:
        groups.setdefault((r["semester"], r["class_name"], r["phase"]), []).append(r)
    kept = [r for g in groups.values() if len(g) >= MIN_GROUP_SIZE for r in g]
    withheld = sum(1 for g in groups.values() if len(g) < MIN_GROUP_SIZE)
    n = len(kept)
    result = {
        "respondents": n,
        "enrolled": enrolled,
        # A rate would reveal how many answered in withheld groups, so omit it then.
        "response_rate": round(n / enrolled, 4) if enrolled and phase and not withheld else None,
        "min_group_size": MIN_GROUP_SIZE,
        "withheld_groups": withheld,
        "suppressed": n == 0 and withheld > 0,
        "sections": [],
        "items": [],
    }
    if n == 0:
        return result

    answers = [json.loads(r["answers"]) for r in kept]
    stats = []
    for it in items:
        if it["type"] == "likert":
            scores = [a["likert"][it["id"]] for a in answers if it["id"] in a.get("likert", {})]
            stats.append({
                **it,
                "n": len(scores),
                "mean": round(mean(scores), 2) if scores else None,
                "sd": round(pstdev(scores), 2) if len(scores) > 1 else None,
                "distribution": [scores.count(v) for v in range(1, 6)],
            })
        else:
            texts = [a["open"][it["id"]] for a in answers if a.get("open", {}).get(it["id"])]
            stats.append({**it, "n": len(texts), "responses": texts})

    for key, label in SECTION_LABELS.items():
        means = [s["mean"] for s in stats if s["section"] == key and s.get("mean") is not None]
        if key != "OQ":
            result["sections"].append({"section": key, "label": label,
                                       "mean": round(mean(means), 2) if means else None})
    result["items"] = stats
    return result
