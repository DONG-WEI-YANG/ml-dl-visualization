import json
from app.db import get_db
from app.quiz.answers import Answer, decode_answer, encode_answer, is_answer_correct, validate_answer


def get_questions_for_week(week: int) -> list[dict]:
    """Fetch quiz questions for a given week from DB (without answers)."""
    db = get_db()
    try:
        rows = db.execute(
            "SELECT id, week, question, options, answer, answers, category FROM quiz_questions WHERE week = ? ORDER BY id",
            (week,),
        ).fetchall()
    finally:
        db.close()
    return [
        {
            "id": row["id"],
            "week": row["week"],
            "question": row["question"],
            "options": json.loads(row["options"]),
            "question_type": "multiple" if isinstance(decode_answer(row), list) else "single",
            "category": row["category"],
        }
        for row in rows
    ]


def get_question_by_id(question_id: str) -> dict | None:
    """Fetch a single question by ID (with answer)."""
    db = get_db()
    try:
        row = db.execute("SELECT * FROM quiz_questions WHERE id = ?", (question_id,)).fetchone()
    finally:
        db.close()
    if not row:
        return None
    return {
        "id": row["id"],
        "week": row["week"],
        "question": row["question"],
        "options": json.loads(row["options"]),
        "answer": decode_answer(row),
        "explanation": row["explanation"],
        "category": row["category"],
    }


def grade_quiz(week: int, answers: dict[str, Answer]) -> dict:
    """Grade quiz answers against DB questions."""
    db = get_db()
    try:
        rows = db.execute(
            "SELECT id, question, options, answer, answers, explanation FROM quiz_questions WHERE week = ? ORDER BY id",
            (week,),
        ).fetchall()
    finally:
        db.close()

    questions = {row["id"]: dict(row) for row in rows}
    ignored_question_ids = sorted(set(answers) - set(questions))
    for qid, selected in answers.items():
        q = questions.get(qid)
        if not q:
            continue
        options = json.loads(q["options"])
        indexes = selected if isinstance(selected, list) else [selected]
        if any(i < 0 or i >= len(options) for i in indexes):
            raise ValueError(f"題目 {qid} 的選項索引超出範圍")

    results = []
    correct = 0
    total = len(questions)

    for qid, q in questions.items():
        selected = answers.get(qid)
        opts = json.loads(q["options"])
        answer = decode_answer(q)
        is_correct = is_answer_correct(answer, selected)
        if is_correct:
            correct += 1
        results.append({
            "id": qid,
            "correct": is_correct,
            "user_answer": selected,
            "correct_answer": answer,
            "answer_text": "、".join(
                opts[i] for i in (answer if isinstance(answer, list) else [answer]) if 0 <= i < len(opts)
            ),
            "explanation": q["explanation"],
        })

    return {
        "week": week,
        "score": correct,
        "total": total,
        "percentage": round(correct / total * 100, 1) if total > 0 else 0,
        "results": results,
        "ignored_question_ids": ignored_question_ids,
    }


# --- Admin CRUD ---

def create_question(data: dict) -> dict | None:
    """Create a new quiz question."""
    db = get_db()
    try:
        db.execute(
            "INSERT INTO quiz_questions (id, week, question, options, answer, answers, explanation, category) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (data["id"], data["week"], data["question"], json.dumps(data["options"], ensure_ascii=False),
             *encode_answer(data["answer"]), data.get("explanation", ""), data.get("category", "concept")),
        )
        db.commit()
    finally:
        db.close()
    return get_question_by_id(data["id"])


def update_question(question_id: str, data: dict) -> dict | None:
    """Update an existing quiz question; raises ValueError if the answer no longer fits the options."""
    if "answer" in data or "options" in data:
        current = get_question_by_id(question_id)
        if current is None:
            return None
        validate_answer(data.get("options", current["options"]), data.get("answer", current["answer"]))
    fields = []
    values = []
    for key in ("week", "question", "explanation", "category"):
        if key in data:
            fields.append(f"{key} = ?")
            values.append(data[key])
    if "answer" in data:
        fields.extend(("answer = ?", "answers = ?"))
        values.extend(encode_answer(data["answer"]))
    if "options" in data:
        fields.append("options = ?")
        values.append(json.dumps(data["options"], ensure_ascii=False))
    if not fields:
        return get_question_by_id(question_id)
    values.append(question_id)
    db = get_db()
    try:
        db.execute(f"UPDATE quiz_questions SET {', '.join(fields)} WHERE id = ?", values)
        db.commit()
    finally:
        db.close()
    return get_question_by_id(question_id)


def delete_question(question_id: str) -> bool:
    """Hard delete a quiz question."""
    db = get_db()
    try:
        cursor = db.execute("DELETE FROM quiz_questions WHERE id = ?", (question_id,))
        db.commit()
    finally:
        db.close()
    return cursor.rowcount > 0


def list_all_questions(week: int | None = None) -> list[dict]:
    """List all questions (with answers) for admin. Optionally filter by week."""
    db = get_db()
    try:
        if week is not None:
            rows = db.execute(
                "SELECT * FROM quiz_questions WHERE week = ? ORDER BY id", (week,)
            ).fetchall()
        else:
            rows = db.execute("SELECT * FROM quiz_questions ORDER BY week, id").fetchall()
    finally:
        db.close()
    return [
        {
            "id": row["id"],
            "week": row["week"],
            "question": row["question"],
            "options": json.loads(row["options"]),
            "answer": decode_answer(row),
            "explanation": row["explanation"],
            "category": row["category"],
        }
        for row in rows
    ]
