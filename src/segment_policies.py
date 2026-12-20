import re

import torch


class SegmentPolicy:

    def build_segments(self, example):
        raise NotImplementedError


class StepSegmentPolicy(SegmentPolicy):

    def __init__(self, data_name: str):
        self.data_name = data_name

    def _split_reasoning_text(self, text: str):
        text = str(text).strip()
        if not text:
            return []
        pieces = re.split(r"(?:\n+|(?<=[.!?])\s+)", text)
        return [piece.strip() for piece in pieces if piece and piece.strip()]

    def _normalize_answer_text(self, answer):
        answer_text = str(answer).replace("####", "").strip()
        if not answer_text:
            return answer_text
        if "icot" in self.data_name:
            parts = answer_text.split()
            if parts:
                answer_text = parts[-1]
        return answer_text

    def build_segments(self, example):
        reasoning_segments = self.build_reasoning_segments(example)

        answer_text = self._normalize_answer_text(example.get("answer", ""))
        answer_segment = f"The answer is: {answer_text}".strip()

        segments = reasoning_segments + [answer_segment]
        return [segment for segment in segments if segment]

    def build_reasoning_segments(self, example):
        reasoning_segments = []

        if isinstance(example.get("steps"), list) and len(example["steps"]) > 0:
            reasoning_segments = [str(step).strip() for step in example["steps"] if str(step).strip()]
        elif isinstance(example.get("cot"), list) and len(example["cot"]) > 0:
            reasoning_segments = [str(step).strip() for step in example["cot"] if str(step).strip()]
        elif isinstance(example.get("cot"), str) and example["cot"].strip():
            reasoning_segments = self._split_reasoning_text(example["cot"])
        elif isinstance(example.get("response"), str) and example["response"].strip():
            reasoning_segments = self._split_reasoning_text(example["response"])

        return reasoning_segments

    def build_answer_segment(self, example):
        answer_text = self._normalize_answer_text(example.get("answer", ""))
        return f"The answer is: {answer_text}".strip()


class FixedTokenSegmentPolicy(SegmentPolicy):

    def __init__(self, data_name: str, tokenizer, token_count: int):
        if token_count <= 0:
            raise ValueError(f"token_count must be positive, got {token_count}.")
        self.step_policy = StepSegmentPolicy(data_name)
        self.tokenizer = tokenizer
        self.token_count = int(token_count)

    def _tokenize(self, text):
        return self.tokenizer(
            text,
            add_special_tokens=False,
            return_attention_mask=False,
        ).input_ids

    def _chunk(self, token_ids):
        return [
            token_ids[start:start + self.token_count]
            for start in range(0, len(token_ids), self.token_count)
        ]

    def build_segments(self, example):
        reasoning_text = " ".join(self.step_policy.build_reasoning_segments(example))
        answer_text = self.step_policy.build_answer_segment(example)

        reasoning_ids = self._tokenize(reasoning_text) if reasoning_text else []
        answer_ids = self._tokenize(answer_text)
        answer_ids.append(self.tokenizer.eos_token_id)

        chunks = self._chunk(reasoning_ids) + self._chunk(answer_ids)
        result = torch.full(
            (len(chunks), self.token_count),
            self.tokenizer.pad_token_id,
            dtype=torch.long,
        )
        for chunk_idx, chunk in enumerate(chunks):
            result[chunk_idx, :len(chunk)] = torch.tensor(chunk, dtype=torch.long)
        return result
