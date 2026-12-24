# Curriculum quiz seed

`seed_v1.json` is the bundled baseline (version `2026-12-24.1`): 174 questions. Weeks 1–8 have three single-choice questions each; weeks 9–18 have 15 each (10 single-choice, 5 multiple-choice). The 54 baseline questions (`q01`–`q03` of every week) are authored from the repository's weekly lectures, with each question carrying its source path. Weeks 3–4 also adapt concepts from the existing assessment template. The other 120 (`q04`–`q15` of weeks 9–18, category `genai`) cover generative-AI terminology. They supplement the weekly lectures; their source is `curriculum/week-XX/genai-terms.md`, which the AI tutor also uses.

`answer` is an option index for single choice, or a list of at least two indexes for multiple choice. The same shape is used by the admin API, submissions and grading results. In SQLite, `answer` stays an integer and the full list is stored as JSON in `answers` (empty for single choice). Multiple choice is graded all-or-nothing in `answers.py:is_answer_correct`.

This is a short weekly concept check, not the template's complete 100-point assessment. It includes no accounts, student records or learning events.

`seed_quiz_questions(conn)` validates the entire bundle before writing and inserts only missing stable IDs. It does not commit or close the connection. Initialization may call it inside its own transaction. Re-running does not overwrite teacher edits, custom questions, or conflicting IDs. Deleting a bundled question allows the next initialization to restore that missing ID; use an edited question to replace baseline content. Bundle version changes must preserve IDs for existing concepts; applying revised wording to an existing database is a separate explicit editorial operation.

Validation requires all 18 weeks, at least three questions per week, unique IDs/options, nonempty wording/explanations, valid answers and a matching curriculum source path (`lecture.md` or `genai-terms.md`). CI additionally checks that lecture source files exist, weeks 9–18 keep the 10 + 5 mix, all weeks serve questions without answers, and their stored answers grade to 100%. Startup validation checks the bundle, not editorial changes already stored in the database.

Run from `platform/backend`:

```powershell
.venv/Scripts/python.exe -m pytest tests/test_quiz_seed.py tests/test_api_quiz.py tests/test_quiz_integrity.py -q
```

After deployment, verify public `/api/quiz/week/1` through `/api/quiz/week/18` each return at least three questions (15 for weeks 9–18). Inspect answer validity through authorized local/admin review; public responses intentionally omit answers. No production writes or deployment are performed by these tests.
