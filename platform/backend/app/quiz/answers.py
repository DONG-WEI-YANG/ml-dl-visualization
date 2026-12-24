"""Answer representation shared by the seed, grading and admin CRUD.

Single choice is an option index (int); multiple choice is a list of at least
two indexes. Storage keeps `answer` as an integer so older rows stay valid and
puts the full list, JSON encoded, in `answers`.
"""
import json
from collections.abc import Mapping
from typing import Any

Answer = int | list[int]


def validate_answer(options: Any, answer: Any) -> None:
    if not isinstance(options, list) or len(options) < 2:
        raise ValueError("選項至少需要 2 個")
    multiple = isinstance(answer, list)
    indexes = answer if multiple else [answer]
    if any(type(i) is not int or not 0 <= i < len(options) for i in indexes):
        raise ValueError("答案索引超出選項範圍")
    if multiple and (len(indexes) < 2 or len(set(indexes)) != len(indexes)):
        raise ValueError("多選題至少需要 2 個不重複的正確答案")


def encode_answer(answer: Answer) -> tuple[int, str]:
    """Return the (`answer`, `answers`) column values."""
    if isinstance(answer, list):
        indexes = sorted(answer)
        return indexes[0], json.dumps(indexes)
    return answer, ""


def decode_answer(row: Mapping[str, Any]) -> Answer:
    return json.loads(row["answers"]) if row["answers"] else row["answer"]


def is_answer_correct(answer: Answer, selected: Answer | None) -> bool:
    """All-or-nothing: a multiple-choice answer must match the full set exactly."""
    if selected is None:
        return False
    if isinstance(answer, list):
        return isinstance(selected, list) and set(selected) == set(answer)
    return selected == answer
