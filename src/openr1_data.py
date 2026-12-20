import hashlib
import json
import re
from pathlib import Path
from typing import Iterable


BOXED_RE = re.compile(r"\\boxed\s*\{")


def read_json_or_jsonl(path: str):
    data_path = Path(path)
    if data_path.suffix == ".jsonl":
        with data_path.open("r", encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]
    with data_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def normalize_problem_key(problem: str) -> str:
    return re.sub(r"\s+", " ", str(problem)).strip()


def problem_bucket(problem: str, modulo: int) -> int:
    if modulo <= 0:
        raise ValueError(f"openr1_eval_modulo must be positive, got {modulo}.")
    digest = hashlib.sha1(normalize_problem_key(problem).encode("utf-8")).hexdigest()
    return int(digest, 16) % modulo


def find_boxed_end(text: str, start: int):
    opening = text.find("{", start)
    if opening < 0:
        return None
    depth = 0
    for idx in range(opening, len(text)):
        if text[idx] == "{":
            depth += 1
        elif text[idx] == "}":
            depth -= 1
            if depth == 0:
                return idx + 1
    return None


def unbox_final_boxed(text: str) -> str:
    text = str(text).strip()
    positions = [match.start() for match in BOXED_RE.finditer(text)]
    if not positions:
        return text
    start = positions[-1]
    opening = text.find("{", start)
    end = find_boxed_end(text, start)
    if opening < 0 or end is None:
        return text
    content = text[opening + 1:end - 1]
    return (text[:start] + content + text[end:]).strip()


def adapt_openr1_row(row: dict, unbox_final_cot_answer: bool = True):
    question = str(row.get("problem", "")).strip()
    reasoning = str(row.get("cot_answer", "")).strip()
    answer = str(row.get("answer", "")).strip()
    if not question or not reasoning or not answer:
        return None
    if unbox_final_cot_answer:
        reasoning = unbox_final_boxed(reasoning)
    if not reasoning:
        return None
    return {
        "question": question,
        "steps": [reasoning],
        "answer": answer,
    }


def split_openr1_rows(
    rows: Iterable[dict],
    split_name: str,
    eval_modulo: int,
    eval_bucket: int,
    unbox_final_cot_answer: bool = True,
):
    if not 0 <= eval_bucket < eval_modulo:
        raise ValueError(
            f"openr1_eval_bucket must be in [0, {eval_modulo}), got {eval_bucket}."
        )
    want_eval = split_name == "eval"
    examples = []
    skipped = 0
    for row in rows:
        problem = row.get("problem", "")
        is_eval = problem_bucket(problem, eval_modulo) == eval_bucket
        if is_eval != want_eval:
            continue
        example = adapt_openr1_row(
            row,
            unbox_final_cot_answer=unbox_final_cot_answer,
        )
        if example is None:
            skipped += 1
            continue
        examples.append(example)
    return examples, skipped
