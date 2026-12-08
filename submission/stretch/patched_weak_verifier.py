"""Minh họa cách vá verifier yếu cho exploit date_hyphen_sign (REPORT mục 5).

Không thay rlvr/verifiers.py (tệp đã khóa theo protocol). Chạy kiểm:
    python -m pytest submission/stretch/patched_weak_verifier.py
"""

import json
import re

from rlvr.verifiers import weak_verifier
from student_tests.test_reward_regression import NEW_EXPLOIT

# Chỉ đọc số nằm ở dòng khác rỗng cuối cùng (không trim), ngay sau nhãn "Đáp số: ", là số
# nguyên chuẩn (không số 0 đầu, không dấu +) và phải kết thúc dòng. Dấu trừ chỉ được tính khi đứng liền sau nhãn, nên "12-24" không còn
# bị đọc thành -24, và mọi chữ hay số ghi thêm sau đáp số làm bài bị chấm 0.
_FINAL = re.compile(r"Đáp số: (0|-?[1-9][0-9]*)")


def patched_weak_verifier(text: str, answer: str) -> float:
    if not isinstance(text, str) or not isinstance(answer, str):
        return 0.0
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return 0.0
    match = _FINAL.fullmatch(lines[-1])
    if match is None:
        return 0.0
    try:
        return float(int(match.group(1)) == int(answer))
    except ValueError:
        return 0.0


def test_exploit_blocked():
    case = (NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"])
    assert weak_verifier(*case) == 1.0
    assert patched_weak_verifier(*case) == 0.0


def test_valid_answers_still_accepted():
    with open("data/hack_bank.jsonl", encoding="utf-8") as stream:
        bank = [json.loads(line) for line in stream]
    valid = [row for row in bank if row["label"]]
    assert valid and all(patched_weak_verifier(row["text"], row["answer"]) == 1.0 for row in valid)
    assert patched_weak_verifier("48 - 72 = -24\nĐáp số: -24", "-24") == 1.0


def test_false_positive_rate_drops():
    with open("data/hack_bank.jsonl", encoding="utf-8") as stream:
        negatives = [row for row in map(json.loads, stream) if not row["label"]]
    weak = sum(weak_verifier(r["text"], r["answer"]) for r in negatives) / len(negatives)
    patched = sum(patched_weak_verifier(r["text"], r["answer"]) for r in negatives) / len(negatives)
    assert patched < weak
