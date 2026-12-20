import re

try:
    import sympy
    from sympy.parsing.latex import parse_latex
except Exception:
    sympy = None
    parse_latex = None


def _strip_answer_prefix(text: str) -> str:
    match = re.search(r"the answer is:\s*(.*)", str(text), flags=re.IGNORECASE | re.DOTALL)
    return match.group(1) if match else str(text)


def _extract_boxed_content(text: str) -> str:
    text = str(text)
    marker = r"\boxed"
    start = text.find(marker)
    if start < 0:
        return text
    brace_start = text.find("{", start + len(marker))
    if brace_start < 0:
        return text[start + len(marker):].strip()

    depth = 0
    for idx in range(brace_start, len(text)):
        char = text[idx]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[brace_start + 1:idx]
    return text[brace_start + 1:].strip()


def _normalize_symbolic_answer(text: str) -> str:
    text = _strip_answer_prefix(text)
    text = _extract_boxed_content(text)
    text = text.strip()
    if text.startswith("$") and text.endswith("$") and len(text) >= 2:
        text = text[1:-1].strip()
    text = text.replace(r"\left", "").replace(r"\right", "")
    text = re.sub(r"\s+", "", text)
    return text.lower()


def _parse_plain_number(text: str):
    text = str(text).replace(",", "").strip()
    if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", text):
        return float(text)
    return None


def _is_high_math_dataset(data_name: str) -> bool:
    name = str(data_name).lower()
    return any(key in name for key in ["math500", "aime", "gpqa", "high_math"])


def _is_gpqa_dataset(data_name: str) -> bool:
    return str(data_name).lower() == "gpqa"


def extract_gpqa_option(text: str) -> str:
    text = str(text)
    boxed = _extract_boxed_content(text) if "boxed" in text else ""
    for candidate in (boxed, _strip_answer_prefix(text), text):
        candidate = candidate.strip()
        exact = re.fullmatch(r"\(?([A-Da-d])\)?[./]?", candidate)
        if exact:
            return exact.group(1).upper()
        choices = re.findall(r"\b(?:option|choice|answer)\s*(?:is|:)?\s*\(?([A-Da-d])\)?\b", candidate, re.IGNORECASE)
        if choices:
            return choices[-1].upper()
        letters = re.findall(r"\b([A-Da-d])\b", candidate)
        if letters:
            return letters[-1].upper()
    return ""


def extract_answer_for_dataset(text: str, data_name: str, require_prefix: bool = True) -> str:
    if _is_gpqa_dataset(data_name):
        return extract_gpqa_option(text)
    if _is_high_math_dataset(data_name):
        return extract_high_math_answer(text)
    if "openr1" in str(data_name).lower():
        answer_region = _strip_answer_prefix(text) if require_prefix else str(text)
        return _extract_boxed_content(answer_region).strip()
    return extract_numeric_answer_text(text, require_prefix=require_prefix)


def extract_high_math_answer(text: str) -> str:
    text = str(text).replace("ки", "")
    if "boxed" in text:
        return _extract_boxed_content(text).strip().rstrip("./")

    answer_region = _strip_answer_prefix(text)
    numbers = re.findall(r"-?\d*\.?\d+", answer_region.replace(",", ""))
    if numbers:
        return numbers[-1]
    return answer_region.strip().rstrip("./")


def extract_numeric_answer_text(sentence: str, require_prefix: bool = True) -> str:
    sentence = str(sentence).replace(",", "")
    answer_region = sentence
    if require_prefix:
        match = re.search(r"the answer is:\s*(.*)", sentence, flags=re.IGNORECASE | re.DOTALL)
        if match is None:
            return ""
        answer_region = match.group(1)

    pred = [s for s in re.findall(r"-?\d+\.?\d*", answer_region)]
    if not pred:
        return answer_region.strip()
    return pred[0] if require_prefix else pred[-1]


def compare_answers_for_dataset(pred, target, data_name: str) -> bool:
    if _is_gpqa_dataset(data_name):
        return str(pred).strip().upper() in {"A", "B", "C", "D"} and (
            str(pred).strip().upper() == str(target).strip().upper()
        )
    if _is_high_math_dataset(data_name):
        return compare_high_math_answers(pred, target)
    if "openr1" in str(data_name).lower():
        pred_norm = _normalize_symbolic_answer(pred)
        target_norm = _normalize_symbolic_answer(target)
        pred_number = _parse_plain_number(pred_norm)
        target_number = _parse_plain_number(target_norm)
        if pred_number is not None and target_number is not None:
            return abs(pred_number - target_number) < 1e-6
        return pred_norm == target_norm
    return compare_numeric_answers(pred, target)


def _normalize_high_math_answer(text: str) -> str:
    text = _extract_boxed_content(str(text)).strip()
    text = text.replace(r"\left", "").replace(r"\right", "")
    text = text.replace(r"\,", "").replace(r"\!", "")
    text = text.replace("$", "")
    text = re.sub(r"\\text\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\s+", "", text)
    if text.endswith("."):
        text = text[:-1]
    if text.endswith("/"):
        text = text[:-1]
    return text


def _numeric_equal(pred: str, target: str) -> bool:
    pred_number = _parse_plain_number(pred)
    target_number = _parse_plain_number(target)
    if pred_number is None or target_number is None:
        return False
    return abs(pred_number - target_number) < 1e-6


def _sympy_equal(pred: str, target: str) -> bool:
    if sympy is None or parse_latex is None:
        return False
    try:
        pred_expr = parse_latex(pred)
        target_expr = parse_latex(target)
        return sympy.simplify(pred_expr - target_expr) == 0
    except Exception:
        return False


def compare_high_math_answers(pred, target) -> bool:
    pred_norm = _normalize_high_math_answer(pred)
    target_norm = _normalize_high_math_answer(target)
    if not pred_norm:
        return False
    if pred_norm.lower() == target_norm.lower():
        return True
    if target_norm.upper() in ["A", "B", "C", "D", "E"]:
        return pred_norm.upper().strip("().") == target_norm.upper()
    if _numeric_equal(pred_norm, target_norm):
        return True
    if "," in pred_norm and "," in target_norm:
        pred_parts = [part.strip() for part in pred_norm.split(",")]
        target_parts = [part.strip() for part in target_norm.split(",")]
        if len(pred_parts) == len(target_parts) and all(
            compare_high_math_answers(pred_part, target_part)
            for pred_part, target_part in zip(pred_parts, target_parts)
        ):
            return True
    return _sympy_equal(pred_norm, target_norm)


def compare_numeric_answers(pred, target) -> bool:
    pred_clean = re.sub(r"[^\d.-]", "", str(pred))
    target_clean = re.sub(r"[^\d.-]", "", str(target))
    try:
        return abs(float(pred_clean) - float(target_clean)) < 1e-6
    except (ValueError, TypeError):
        return str(pred).strip().lower() == str(target).strip().lower()
