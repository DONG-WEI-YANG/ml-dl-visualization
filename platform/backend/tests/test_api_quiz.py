"""Integration tests for quiz endpoints."""
import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

@pytest.fixture(autouse=True)
def seeded_quiz_db(tmp_path, monkeypatch):
    """Clone the isolated test DB and seed real curriculum questions per test."""
    import sqlite3
    import app.db as db_module
    from app.quiz.seed import seed_quiz_questions
    path = tmp_path / 'quiz.db'
    source = db_module.get_db()
    target = sqlite3.connect(path)
    source.backup(target)
    source.close()
    target.execute('DELETE FROM quiz_questions')
    seed_quiz_questions(target)
    target.commit()
    target.close()
    monkeypatch.setattr(db_module, 'DB_PATH', path)


def test_get_quiz_week_1():
    resp = client.get("/api/quiz/week/1")
    assert resp.status_code == 200
    data = resp.json()
    assert data["week"] == 1
    assert len(data["questions"]) == 3
    # Answers and explanations should not be included; category should be
    for q in data["questions"]:
        assert "id" in q
        assert "question" in q
        assert "options" in q
        assert "category" in q
        assert "answer" not in q
        assert "explanation" not in q


@pytest.mark.parametrize("week", range(2, 19))
def test_get_quiz_all_other_weeks(week):
    resp = client.get(f"/api/quiz/week/{week}")
    assert resp.status_code == 200
    questions = resp.json()["questions"]
    assert len(questions) == (3 if week < 9 else 15)
    assert sum(q["question_type"] == "multiple" for q in questions) == (0 if week < 9 else 5)
    assert all("answer" not in q and "answers" not in q for q in questions)


def test_get_quiz_invalid_week():
    resp = client.get("/api/quiz/week/99")
    assert resp.status_code == 200
    assert resp.json()["questions"] == []


def test_submit_quiz():
    # Get questions first
    resp = client.get("/api/quiz/week/1")
    questions = resp.json()["questions"]
    # Submit answers (first option for each)
    answers = {q["id"]: 0 for q in questions}
    resp = client.post("/api/quiz/submit", json={"week": 1, "answers": answers})
    assert resp.status_code == 200
    data = resp.json()
    assert "score" in data
    assert "total" in data
    assert "percentage" in data
    assert data["total"] == 3


def test_submit_quiz_empty_answers():
    resp = client.post("/api/quiz/submit", json={"week": 1, "answers": {}})
    assert resp.status_code == 200
    assert resp.json()["score"] == 0


def _admin_headers():
    resp = client.post("/api/auth/login", json={"username": "admin", "password": "admin123"})
    return {"Authorization": f"Bearer {resp.json()['access_token']}"}


def test_admin_create_question_missing_fields_is_chinese():
    resp = client.post("/api/admin/quiz/questions", json={"id": "err-q1"}, headers=_admin_headers())
    assert resp.status_code == 400
    detail = resp.json()["detail"]
    assert "缺少必要欄位" in detail
    assert "options" in detail and "{" not in detail


def test_admin_create_question_too_few_options_is_chinese():
    resp = client.post(
        "/api/admin/quiz/questions",
        json={"id": "err-q2", "week": 1, "question": "Q?", "options": ["a"], "answer": 0},
        headers=_admin_headers(),
    )
    assert resp.status_code == 400
    assert "選項" in resp.json()["detail"]


def test_admin_create_question_bad_answer_index_is_chinese():
    resp = client.post(
        "/api/admin/quiz/questions",
        json={"id": "err-q3", "week": 1, "question": "Q?", "options": ["a", "b"], "answer": 5},
        headers=_admin_headers(),
    )
    assert resp.status_code == 400
    assert "答案" in resp.json()["detail"]


def test_admin_create_question_duplicate_id_is_chinese():
    headers = _admin_headers()
    resp = client.post(
        "/api/admin/quiz/questions",
        json={"id": "err-q4", "week": 1, "question": "Q?", "options": ["a", "b"], "answer": 0},
        headers=headers,
    )
    assert resp.status_code == 200
    resp = client.post(
        "/api/admin/quiz/questions",
        json={"id": "err-q4", "week": 1, "question": "Q?", "options": ["a", "b"], "answer": 0},
        headers=headers,
    )
    assert resp.status_code == 400
    assert "已存在" in resp.json()["detail"]


def test_admin_update_question_not_found_is_chinese():
    resp = client.put(
        "/api/admin/quiz/questions/does-not-exist", json={"question": "x"}, headers=_admin_headers()
    )
    assert resp.status_code == 404
    assert "不存在" in resp.json()["detail"]


def test_admin_delete_question_not_found_is_chinese():
    resp = client.delete("/api/admin/quiz/questions/does-not-exist", headers=_admin_headers())
    assert resp.status_code == 404
    assert "不存在" in resp.json()["detail"]

@pytest.mark.parametrize('week', range(1, 19))
def test_seed_answers_grade_to_full_score(week):
    from app.quiz.seed import load_seed
    questions = [q for q in load_seed()['questions'] if q['week'] == week]
    response = client.post('/api/quiz/submit', json={
        'week': week, 'answers': {q['id']: q['answer'] for q in questions},
    })
    assert response.status_code == 200
    result = response.json()
    assert result['total'] == result['score'] == len(questions) == (3 if week < 9 else 15)
    assert result['percentage'] == 100
    assert all(row['correct'] for row in result['results'])


def _create_multiple(answer, qid="multi-q1"):
    return client.post(
        "/api/admin/quiz/questions",
        json={"id": qid, "week": 99, "question": "Q?", "options": ["a", "b", "c", "d"], "answer": answer},
        headers=_admin_headers(),
    )


@pytest.mark.parametrize("selected, correct", [
    ([0, 2], True), ([2, 0], True), ([0], False), ([0, 1, 2], False), ([], False), (0, False),
])
def test_multiple_choice_requires_exact_set(selected, correct):
    assert _create_multiple([2, 0]).json()["question"]["answer"] == [0, 2]
    resp = client.post("/api/quiz/submit", json={"week": 99, "answers": {"multi-q1": selected}})
    assert resp.status_code == 200
    row = resp.json()["results"][0]
    assert row["correct"] is correct
    assert row["correct_answer"] == [0, 2]
    assert row["user_answer"] == selected
    assert row["answer_text"] == "a、c"


def test_multiple_choice_rejects_out_of_range_selection():
    _create_multiple([0, 2])
    resp = client.post("/api/quiz/submit", json={"week": 99, "answers": {"multi-q1": [0, 4]}})
    assert resp.status_code == 422


@pytest.mark.parametrize("answer", [[0], [], [0, 0], [0, 4], [0, True], -1, True, "0"])
def test_admin_create_rejects_invalid_answers(answer):
    assert _create_multiple(answer).status_code == 400


def test_admin_update_switches_type_and_validates_against_stored_options():
    headers = _admin_headers()
    url = "/api/admin/quiz/questions/multi-q1"
    _create_multiple(1)
    assert client.put(url, json={"answer": [1, 3]}, headers=headers).json()["question"]["answer"] == [1, 3]
    assert client.put(url, json={"options": ["a", "b"]}, headers=headers).status_code == 400
    assert client.put(url, json={"question": "New?"}, headers=headers).json()["question"]["answer"] == [1, 3]
    assert client.put(url, json={"answer": 2}, headers=headers).json()["question"]["answer"] == 2
    assert client.get("/api/quiz/week/99").json()["questions"][0]["question_type"] == "single"


def test_init_db_upgrades_database_without_answers_column(tmp_path, monkeypatch):
    import app.db as db_module
    monkeypatch.setattr(db_module, "DB_PATH", tmp_path / "old.db")
    with db_module.db_connection() as conn:
        conn.execute("CREATE TABLE quiz_questions (id TEXT PRIMARY KEY, week INTEGER NOT NULL, question TEXT NOT NULL, "
                     "options TEXT NOT NULL, answer INTEGER NOT NULL, explanation TEXT NOT NULL DEFAULT '', "
                     "category TEXT NOT NULL DEFAULT 'concept', created_at TIMESTAMP)")
        conn.execute("INSERT INTO quiz_questions (id, week, question, options, answer) "
                     "VALUES ('curriculum-w09-q01', 9, 'Teacher edit', '[\"A\", \"B\"]', 1)")
    db_module.init_db()
    from app.quiz.questions import get_question_by_id, list_all_questions
    kept = get_question_by_id("curriculum-w09-q01")
    assert (kept["question"], kept["answer"]) == ("Teacher edit", 1)
    assert len(list_all_questions()) == 174
