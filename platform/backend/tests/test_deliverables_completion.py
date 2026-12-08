"""Deliverables promised in the closure report: survey, assessment toolkit,
staff-only teacher guide, printable horizontal rules and seeded-quiz corrections."""
import json
import sqlite3

from fastapi.testclient import TestClient

from app.api.curriculum_routes import _md_to_html
from app.api.survey_routes import load_items
from app.auth.utils import create_token, hash_password
from app.db import db_connection
from app.main import app
from app.quiz.seed import apply_seed_corrections

client = TestClient(app)


def _user(username: str, role: str, semester: str = "115-1", class_name: str = "智照一甲"):
    with db_connection() as conn:
        cur = conn.execute(
            "INSERT INTO users (username, password_hash, display_name, role, semester, class_name) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (username, hash_password("deliverables-pass"), username, role, semester, class_name),
        )
        uid = int(cur.lastrowid)
        if role == "student":
            conn.execute(
                "INSERT OR IGNORE INTO enrollments(student_id, semester, class_name) VALUES (?, ?, ?)",
                (uid, semester, class_name),
            )
    return uid, {"Authorization": f"Bearer {create_token(uid, username, role)}"}


def _full_answers(score: int = 4) -> dict:
    items = load_items()
    return {
        "likert": {it["id"]: score for it in items if it["type"] == "likert"},
        "open": {"OQ-1": "梯度下降的視覺化最有幫助"},
    }


# --- survey -----------------------------------------------------------------

def test_survey_items_come_from_markdown():
    items = load_items()
    likert = [it for it in items if it["type"] == "likert"]
    assert len(likert) == 15
    assert {it["section"] for it in likert} == {"CC", "PX", "AI"}
    assert [it["id"] for it in items if it["type"] == "open"] == ["OQ-1", "OQ-2", "OQ-3"]


def test_student_submits_once_per_phase_and_answers_stay_anonymous():
    uid, headers = _user("survey_student_once", "student", semester="115-9", class_name="甲")
    body = {"phase": "midterm", **_full_answers(5)}

    first = client.post("/api/survey", json=body, headers=headers)
    again = client.post("/api/survey", json=body, headers=headers)
    state = client.get("/api/survey", headers=headers).json()

    assert first.status_code == 200
    assert again.status_code == 409
    assert {p["key"]: p["submitted"] for p in state["phases"]} == {"midterm": True, "final": False}
    with db_connection() as conn:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(survey_responses)")}
        stored = conn.execute(
            "SELECT * FROM survey_responses WHERE semester = '115-9'").fetchall()
    assert "user_id" not in cols and "submitted_at" not in cols
    assert len(stored) == 1 and str(uid) not in stored[0]["answers"]


def test_survey_rejects_incomplete_or_out_of_range_answers():
    _, headers = _user("survey_student_invalid", "student")
    answers = _full_answers()
    missing = dict(answers, likert=dict(list(answers["likert"].items())[:-1]))
    out_of_range = dict(answers, likert={k: 6 for k in answers["likert"]})

    assert client.post("/api/survey", json={"phase": "final", **missing}, headers=headers).status_code == 422
    assert client.post("/api/survey", json={"phase": "final", **out_of_range}, headers=headers).status_code == 422


def test_only_students_submit_and_only_staff_read_summary():
    _, teacher = _user("survey_teacher", "teacher")
    _, student = _user("survey_student_reader", "student")

    assert client.post("/api/survey", json={"phase": "final", **_full_answers()}, headers=teacher).status_code == 403
    assert client.get("/api/survey/summary", headers=student).status_code == 403
    assert client.get("/api/survey/summary").status_code == 401


def _assign(teacher_id: int, student_id: int):
    with db_connection() as conn:
        conn.execute("INSERT OR IGNORE INTO teacher_students (teacher_id, student_id) VALUES (?, ?)",
                     (teacher_id, student_id))


def _class_answers(semester, klass, scores, prefix):
    ids = []
    for i, score in enumerate(scores):
        uid, h = _user(f"{prefix}_{i}", "student", semester=semester, class_name=klass)
        ids.append(uid)
        assert client.post("/api/survey", json={"phase": "final", **_full_answers(score)}, headers=h).status_code == 200
    return ids


def test_summary_reports_means_distribution_and_response_rate():
    semester, klass = "115-8", "統計班"
    _class_answers(semester, klass, [5, 5, 3, 3, 4], "survey_stat")
    _user("survey_stat_absent", "student", semester=semester, class_name=klass)  # enrolled, no answer
    _, admin = _user("survey_stat_admin", "admin")

    data = client.get(
        "/api/survey/summary",
        params={"semester": semester, "class_name": klass, "phase": "final"},
        headers=admin,
    ).json()

    cc1 = next(it for it in data["items"] if it["id"] == "CC-1")
    assert data["respondents"] == 5 and data["enrolled"] == 6 and not data["suppressed"]
    assert data["response_rate"] == round(5 / 6, 4)
    assert cc1["mean"] == 4.0 and cc1["distribution"] == [0, 0, 2, 1, 2]
    oq1 = next(it for it in data["items"] if it["id"] == "OQ-1")
    assert oq1["n"] == 5


def test_small_groups_are_suppressed_to_protect_anonymity():
    semester, klass = "115-7", "小班"
    _class_answers(semester, klass, [5, 1], "survey_small")
    _, admin = _user("survey_small_admin", "admin")

    data = client.get("/api/survey/summary", params={"semester": semester, "class_name": klass},
                      headers=admin).json()

    assert data["respondents"] == 0 and data["suppressed"] is True  # exact count not revealed
    assert data["items"] == [] and data["sections"] == []


def test_small_class_cannot_be_recovered_by_subtracting_filters():
    semester = "115-5"
    _class_answers(semester, "大班", [4] * 5, "survey_big")
    _class_answers(semester, "獨班", [1], "survey_lone")
    _, admin = _user("survey_diff_admin", "admin")

    whole = client.get("/api/survey/summary", params={"semester": semester, "phase": "final"},
                       headers=admin).json()
    big = client.get("/api/survey/summary", params={"semester": semester, "class_name": "大班", "phase": "final"},
                     headers=admin).json()

    # The lone answer never enters any aggregate, so whole == big.
    assert whole["respondents"] == big["respondents"] == 5
    assert whole["withheld_groups"] == 1 and whole["response_rate"] is None
    assert whole["sections"] == big["sections"]
    oq1 = next(it for it in whole["items"] if it["id"] == "OQ-1")
    assert len(oq1["responses"]) == 5


def test_same_students_in_two_phases_do_not_pass_the_threshold():
    semester, klass = "115-4", "雙階段班"
    hs = []
    for i in range(3):
        _, h = _user(f"survey_twice_{i}", "student", semester=semester, class_name=klass)
        hs.append(h)
    for h in hs:
        for phase in ("midterm", "final"):
            assert client.post("/api/survey", json={"phase": phase, **_full_answers(3)}, headers=h).status_code == 200
    _, admin = _user("survey_twice_admin", "admin")

    data = client.get("/api/survey/summary", params={"semester": semester, "class_name": klass},
                      headers=admin).json()

    assert data["suppressed"] is True and data["items"] == []  # 6 rows, but only 3 people


def test_teacher_only_sees_groups_of_assigned_students():
    mine = _class_answers("115-6", "甲班", [4] * 5, "survey_mine")
    _class_answers("115-6", "乙班", [1] * 5, "survey_other")
    teacher_id, teacher = _user("survey_scoped_teacher", "teacher")
    _assign(teacher_id, mine[0])

    own = client.get("/api/survey/summary", params={"semester": "115-6"}, headers=teacher).json()
    other = client.get("/api/survey/summary", params={"semester": "115-6", "class_name": "乙班"},
                       headers=teacher).json()

    assert own["respondents"] == 5 and own["enrolled"] == 1
    assert next(it for it in own["items"] if it["id"] == "CC-1")["mean"] == 4.0
    assert other["respondents"] == 0


# --- curriculum access --------------------------------------------------------

def test_teacher_guide_requires_staff_but_rubric_is_public():
    _, student = _user("guide_student", "student")
    _, teacher = _user("guide_teacher", "teacher")

    assert client.get("/api/curriculum/week/4/teacher-guide").status_code == 401
    assert client.get("/api/curriculum/week/4/teacher-guide", headers=student).status_code == 403
    guide = client.get("/api/curriculum/week/4/teacher-guide", headers=teacher)
    rubric = client.get("/api/curriculum/week/4/rubric")

    assert guide.status_code == 200 and guide.text.startswith("<!DOCTYPE html>")
    assert rubric.status_code == 200 and "<table" in rubric.text


def test_asset_route_serves_only_figures():
    # The asset route must not become a side door to the staff-only teacher guide.
    assert client.get("/api/curriculum/week/4/assets/teacher-guide.md").status_code == 404
    assert client.get("/api/curriculum/week/4/assets/lecture.md").status_code == 404


def test_assessment_toolkit_is_listed_and_downloadable_for_staff():
    _, teacher = _user("toolkit_teacher", "teacher")
    _, student = _user("toolkit_student", "student")

    listing = client.get("/api/curriculum/assessment", headers=teacher).json()["tools"]
    assert {t["key"] for t in listing} == {"concept-quiz-template", "satisfaction-survey", "project-rubric"}
    assert all(t["exists"] for t in listing)
    assert client.get("/api/curriculum/assessment/project-rubric", headers=teacher).status_code == 200
    assert client.get("/api/curriculum/assessment/project-rubric", headers=student).status_code == 403
    assert client.get("/api/curriculum/assessment/nope", headers=teacher).status_code == 404


def test_markdown_horizontal_rule_renders_as_hr(tmp_path):
    md = tmp_path / "x.md"
    md.write_text("上段\n\n---\n\n下段\n", encoding="utf-8")
    out = _md_to_html(md, "t")
    assert '<hr class="md-hr"/>' in out
    assert "<p>---</p>" not in out


# --- quiz corrections ---------------------------------------------------------

def _quiz_db(options: list[str]) -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE quiz_questions (id TEXT PRIMARY KEY, options TEXT)")
    conn.execute("INSERT INTO quiz_questions VALUES ('curriculum-w07-q01', ?)",
                 (json.dumps(options, ensure_ascii=False),))
    return conn


def test_seed_correction_fixes_published_typo():
    conn = _quiz_db(["限制模型複雜度以緩解過擬合", "保證训练誤差為零", "使所有葉節點消失"])
    assert apply_seed_corrections(conn) == 1
    stored = json.loads(conn.execute("SELECT options FROM quiz_questions").fetchone()[0])
    assert stored[1] == "保證訓練誤差為零"


def test_seed_correction_never_overrides_teacher_edit():
    edited = ["限制深度", "老師改過的選項", "其他"]
    conn = _quiz_db(edited)
    assert apply_seed_corrections(conn) == 0
    assert json.loads(conn.execute("SELECT options FROM quiz_questions").fetchone()[0]) == edited
