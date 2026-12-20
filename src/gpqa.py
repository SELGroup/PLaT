import random


GPQA_OPTION_LETTERS = "ABCD"
GPQA_REQUIRED_FIELDS = (
    "Question",
    "Correct Answer",
    "Incorrect Answer 1",
    "Incorrect Answer 2",
    "Incorrect Answer 3",
)


def build_gpqa_records(raw_examples, data_path):
    records = []
    for index, example in enumerate(raw_examples):
        missing = [field for field in GPQA_REQUIRED_FIELDS if not str(example.get(field, "")).strip()]
        if missing:
            raise ValueError(
                "GPQA formal evaluation requires the raw GPQA-Diamond schema "
                f"({', '.join(GPQA_REQUIRED_FIELDS)}). Missing {missing} at sample {index} in {data_path}. "
                "The flattened problem/answer file cannot be used because it has lost the options."
            )
        options = [
            (str(example["Correct Answer"]).strip(), True),
            (str(example["Incorrect Answer 1"]).strip(), False),
            (str(example["Incorrect Answer 2"]).strip(), False),
            (str(example["Incorrect Answer 3"]).strip(), False),
        ]
        random.Random(42 + index).shuffle(options)

        option_lines = []
        correct_letter = None
        for option_index, (option_text, is_correct) in enumerate(options):
            letter = GPQA_OPTION_LETTERS[option_index]
            option_lines.append(f"({letter}) {option_text}")
            if is_correct:
                correct_letter = letter
        records.append(
            {
                "question": (
                    f"{str(example['Question']).strip()}\n"
                    f"{chr(10).join(option_lines)}"
                    "\nPlease provide the option letter (A, B, C, or D) as your final answer."
                ),
                "answer": correct_letter,
                "steps": [],
            }
        )
    return records
