import json
import hashlib
import logging
import math
import os
import platform
import csv
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch
import transformers
from peft import LoraConfig, TaskType
from safetensors.torch import load_file
from tqdm import tqdm

from src.answer_judge import (
    compare_answers_for_dataset,
    compare_numeric_answers,
    extract_answer_for_dataset,
    extract_numeric_answer_text,
)
from src.gpqa import build_gpqa_records
from src.model import PLaTModel, DataArguments, ModelArguments, TrainingArguments


FROZEN_TEMPERATURE = 0.9
FROZEN_TOP_K = 0
FROZEN_TOP_P = 1.0
FROZEN_SEED = 123
FROZEN_SAMPLE_K = 128
FROZEN_REPORT_KS = (1, 32, 64, 128)


@dataclass
class TestArguments:
    data_path: str = field(default="data/gsm_test.json")
    k: int = field(default=1, metadata={"help": "Number of sampled completions per question."})
    report_ks: str = field(default="1", metadata={"help": "Comma-separated k values to report from one run."})
    do_sample: bool = field(default=False, metadata={"help": "Use sampling. False is greedy and forces k=1."})
    temperature: float = field(default=FROZEN_TEMPERATURE)
    top_k: int = field(default=FROZEN_TOP_K)
    top_p: float = field(default=FROZEN_TOP_P)
    max_test_samples: Optional[int] = field(default=None)
    output_filename: Optional[str] = field(default=None)
    lazy_decode: bool = field(default=False)
    independent_state_rng: bool = field(default=False)
    sample_chunk_size: int = field(
        default=1,
        metadata={"help": "Number of samples per question generated in one batched model.inf call."},
    )
    load_checkpoint_config: bool = field(
        default=True,
        metadata={"help": "Restore PLaT architecture and rollout settings from checkpoint config."},
    )
    split: str = field(default="test")
    eval_seed: int = field(default=FROZEN_SEED)
    source_commit: str = field(default="unknown")
    formal_eval: bool = field(default=False)
    performance_probe: bool = field(default=False)
    resume: bool = field(default=False)


def sha256(file_path):
    digest = hashlib.sha256()
    with open(file_path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(file_path, value):
    path = Path(file_path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def atomic_torch_save(file_path, value):
    path = Path(file_path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def read_json(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_json_or_jsonl(file_path):
    path = Path(file_path)
    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))
    if path.suffix == ".jsonl":
        rows = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    rows.append(json.loads(line))
        return rows
    return read_json(file_path)


def is_high_math_dataset(data_name):
    name = str(data_name).lower()
    return any(key in name for key in ["math500", "aime", "gpqa", "high_math"])


def is_gpqa_dataset(data_name):
    return str(data_name).lower() == "gpqa"


def get_question_text(example, data_name):
    if is_high_math_dataset(data_name):
        return str(example.get("problem", example.get("question", ""))).strip()
    return str(example["question"]).strip().replace("  ", " ")


def get_gold_answer(example, data_name):
    if is_high_math_dataset(data_name) or "openr1" in str(data_name).lower():
        return str(example["answer"])
    return str(normalize_answer(example["answer"]))


def build_lora_config(model_args):
    task_type = TaskType.CAUSAL_LM
    model_name = model_args.model_name_or_path.lower()
    if any(name in model_name for name in ["llama", "mistral", "falcon", "qwen"]):
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"]
    elif "phi" in model_name:
        target_modules = ["q_proj", "k_proj", "v_proj", "dense", "fc1", "fc2"]
    elif "gpt2" in model_name:
        target_modules = ["c_attn", "c_proj", "c_fc"]
    else:
        raise ValueError(f"Unsupported model for LoRA target modules: {model_args.model_name_or_path}")

    return LoraConfig(
        task_type=task_type,
        inference_mode=False,
        r=model_args.lora_r,
        lora_alpha=model_args.lora_alpha,
        lora_dropout=model_args.lora_dropout,
        target_modules=target_modules,
        init_lora_weights=True,
    )


def checkpoint_weight_path(ckpt_dir):
    safetensors_path = os.path.join(ckpt_dir, "model.safetensors")
    if os.path.exists(safetensors_path):
        return safetensors_path
    pytorch_path = os.path.join(ckpt_dir, "pytorch_model.bin")
    if os.path.exists(pytorch_path):
        return pytorch_path
    raise FileNotFoundError(f"No model.safetensors or pytorch_model.bin in {ckpt_dir}")


def load_state_dict(ckpt_dir):
    weight_path = checkpoint_weight_path(ckpt_dir)
    if weight_path.endswith(".safetensors"):
        return load_file(weight_path)
    return torch.load(weight_path, map_location="cpu")


def sample_chunk_paths(round_dir, start, count):
    stem = f"sample_chunk_{start:03d}_{count:03d}"
    return round_dir / f"{stem}.json", round_dir / f"{stem}.rng.pt"


def completed_sample_count(round_dir, sample_k, sample_chunk_size):
    completed = 0
    while completed < sample_k:
        count = min(sample_chunk_size, sample_k - completed)
        payload_path, rng_path = sample_chunk_paths(round_dir, completed, count)
        if not payload_path.is_file() or not rng_path.is_file():
            break
        completed += count
    return completed


def apply_checkpoint_config(model_args, training_args, ckpt_dir):
    config_path = os.path.join(ckpt_dir, "plat_config.json")
    if not os.path.exists(config_path):
        raise FileNotFoundError(
            f"Missing {config_path}. Pass --load_checkpoint_config False only for an intentional manual reconstruction."
        )

    checkpoint_config = read_json(config_path)
    for key, value in checkpoint_config.get("model", {}).items():
        if hasattr(model_args, key):
            setattr(model_args, key, value)
    for key, value in checkpoint_config.get("training", {}).items():
        if hasattr(training_args, key):
            setattr(training_args, key, value)
    return checkpoint_config


def normalize_answer(example_answer):
    if isinstance(example_answer, bool):
        return example_answer
    if example_answer in ["True", "False"]:
        return example_answer == "True"
    if isinstance(example_answer, str) and example_answer in "ABCDE":
        return example_answer
    answer = str(example_answer)
    if "####" in answer:
        answer = answer.split("####")[-1]
    answer = answer.replace(",", "").strip()
    try:
        return float(answer)
    except ValueError:
        return float("inf")


def extract_answer_text(sentence: str, require_prefix: bool = True):
    return extract_numeric_answer_text(sentence, require_prefix=require_prefix)


def compare_answers(pred, target) -> bool:
    return compare_numeric_answers(pred, target)


def parse_report_ks(report_ks, max_k):
    parsed = sorted({int(k.strip()) for k in report_ks.split(",") if k.strip()})
    parsed = [k for k in parsed if 1 <= k <= max_k]
    return parsed or [max_k]


def build_question_batches(questions, tokenizer, model, training_args, batch_size, device):
    batches = []
    eval_step = math.ceil(len(questions) / batch_size)
    for step in range(eval_step):
        batch_questions = questions[step * batch_size: (step + 1) * batch_size]
        batch = tokenizer(
            batch_questions,
            return_tensors="pt",
            padding="longest",
            truncation=True,
            max_length=training_args.model_max_length,
        )

        if training_args.remove_eos:
            bot_tensor = torch.tensor([model.bot_id], dtype=torch.long).expand(batch["input_ids"].size(0), 1)
        else:
            bot_tensor = torch.tensor([tokenizer.eos_token_id, model.bot_id], dtype=torch.long).expand(batch["input_ids"].size(0), 2)

        batch["input_ids"] = torch.cat((batch["input_ids"], bot_tensor), dim=1)
        batch["attention_mask"] = torch.cat((batch["attention_mask"], torch.ones_like(bot_tensor)), dim=1)
        batches.append({key: value.to(device) for key, value in batch.items()})
    return batches


def strip_position_top5(state_decodes):
    cleaned = []
    for state_decode in state_decodes:
        if isinstance(state_decode, dict):
            cleaned.append({key: value for key, value in state_decode.items() if key != "position_top5"})
        else:
            cleaned.append(state_decode)
    return cleaned


def strict_formal_eval_args(test_args):
    expected_report = ",".join(str(k) for k in FROZEN_REPORT_KS)
    problems = []
    if test_args.split != "test":
        problems.append("--split must be test")
    if not test_args.do_sample:
        problems.append("--do_sample must be True")
    if test_args.k != FROZEN_SAMPLE_K:
        problems.append(f"--k must be {FROZEN_SAMPLE_K}")
    if parse_report_ks(test_args.report_ks, test_args.k) != list(FROZEN_REPORT_KS):
        problems.append(f"--report_ks must be {expected_report}")
    if abs(float(test_args.temperature) - FROZEN_TEMPERATURE) > 1e-12:
        problems.append(f"--temperature must be {FROZEN_TEMPERATURE}")
    if int(test_args.top_k) != FROZEN_TOP_K:
        problems.append(f"--top_k must be {FROZEN_TOP_K}")
    if abs(float(test_args.top_p) - FROZEN_TOP_P) > 1e-12:
        problems.append(f"--top_p must be {FROZEN_TOP_P}")
    if int(test_args.eval_seed) != FROZEN_SEED:
        problems.append(f"--eval_seed must be {FROZEN_SEED}")
    if test_args.lazy_decode:
        problems.append("--lazy_decode must be False")
    if test_args.independent_state_rng:
        problems.append("--independent_state_rng must be False")
    if test_args.max_test_samples is not None:
        problems.append("--max_test_samples is not allowed for formal test")
    if problems:
        raise ValueError("Formal evaluation config mismatch: " + "; ".join(problems))


def validate_complete_records(sample_records, expected_count):
    for expected_index, record in enumerate(sample_records):
        if record["index"] != expected_index:
            raise AssertionError("Record order does not match dataset order.")
        predictions = record["predictions"]
        if len(predictions) != expected_count:
            raise AssertionError(
                f"Question {expected_index} has {len(predictions)} predictions, expected {expected_count}."
            )
        sample_indices = [prediction["sample_idx"] for prediction in predictions]
        if sample_indices != list(range(expected_count)):
            raise AssertionError(f"Question {expected_index} sample order is not complete and ordered.")


def generate_prediction_records(
    model,
    question_batches,
    gold_answers,
    data_name,
    training_args,
    test_args,
    chunk_start,
    chunk_count,
    do_sample,
):
    records_by_generation = [[] for _ in range(chunk_count)]
    decoded_tokens_by_generation = [0 for _ in range(chunk_count)]
    total_decoded_tokens = 0
    with torch.no_grad():
        offset = 0
        for batch_idx, batch in enumerate(question_batches):
            sampling_seed = None
            if do_sample and test_args.independent_state_rng:
                sampling_seed = (
                    int(test_args.eval_seed)
                    + chunk_start * 10_000_019
                    + batch_idx * 100_003
                )
            expanded_batch = {
                key: value.repeat_interleave(chunk_count, dim=0)
                for key, value in batch.items()
            }
            gen_outputs = model.inf(
                encoder_input_ids=expanded_batch["input_ids"],
                encoder_attention_mask=expanded_batch["attention_mask"],
                max_new_tokens=training_args.gen_eval_max_new_tokens,
                temperature=test_args.temperature,
                top_k=test_args.top_k,
                top_p=test_args.top_p,
                do_sample=do_sample,
                max_latent_states=training_args.max_rollout_steps,
                lazy_decode=test_args.lazy_decode,
                sampling_seed=sampling_seed,
            )
            total_decoded_tokens += gen_outputs["decoded_token_count"]
            expected_outputs = batch["input_ids"].size(0) * chunk_count
            if len(gen_outputs["pred_text"]) != expected_outputs:
                raise RuntimeError(
                    f"Expected {expected_outputs} outputs, got {len(gen_outputs['pred_text'])}."
                )
            for local_idx in range(batch["input_ids"].size(0)):
                record_idx = offset + local_idx
                for chunk_idx in range(chunk_count):
                    output_idx = local_idx * chunk_count + chunk_idx
                    pred_text = gen_outputs["pred_text"][output_idx]
                    pred_answer = extract_answer_for_dataset(
                        pred_text,
                        data_name=data_name,
                        require_prefix=True,
                    )
                    is_correct = compare_answers_for_dataset(
                        pred_answer,
                        gold_answers[record_idx],
                        data_name=data_name,
                    )
                    token_count = sum(
                        int(state.get("decoded_token_count", 0))
                        for state in gen_outputs["state_decodes"][output_idx]
                        if isinstance(state, dict)
                    )
                    decoded_tokens_by_generation[chunk_idx] += token_count
                    records_by_generation[chunk_idx].append(
                        {
                            "index": record_idx,
                            "sample_idx": chunk_start + chunk_idx,
                            "pred_text": pred_text,
                            "pred_answer": pred_answer,
                            "is_correct": is_correct,
                            "decoded_token_count": token_count,
                            "state_decodes": strip_position_top5(
                                gen_outputs["state_decodes"][output_idx]
                            ),
                        }
                    )
            offset += batch["input_ids"].size(0)
    return records_by_generation, decoded_tokens_by_generation, total_decoded_tokens


def materialize_records(base_records, greedy_records, round_dir, sample_k, sample_chunk_size):
    sample_records = []
    for idx, record in enumerate(base_records):
        if greedy_records[idx]["index"] != idx:
            raise AssertionError("Greedy record order does not match dataset order.")
        greedy_compact = {
            key: value for key, value in greedy_records[idx].items()
            if key != "state_decodes"
        }
        sample_records.append(
            {
                **record,
                "greedy_prediction": greedy_compact,
                "predictions": [],
            }
        )
    sampled_decoded_tokens = 0
    if sample_k:
        for start in range(0, sample_k, sample_chunk_size):
            count = min(sample_chunk_size, sample_k - start)
            payload_path, _ = sample_chunk_paths(round_dir, start, count)
            payload = read_json(payload_path)
            if payload.get("start") != start or payload.get("count") != count:
                raise AssertionError("Sample chunk metadata does not match its filename.")
            records_by_generation = payload.get("records_by_generation", [])
            if len(records_by_generation) != count:
                raise AssertionError("Sample chunk has an unexpected number of generations.")
            for generation_offset, records in enumerate(records_by_generation):
                sample_idx = start + generation_offset
                if len(records) != len(sample_records):
                    raise AssertionError("Sample chunk question count does not match dataset.")
                for expected_index, prediction in enumerate(records):
                    if prediction["index"] != expected_index:
                        raise AssertionError("Sample chunk order does not match dataset order.")
                    if prediction["sample_idx"] != sample_idx:
                        raise AssertionError("Sample index does not match chunk position.")
                    prediction_compact = {
                        key: value for key, value in prediction.items()
                        if key != "state_decodes"
                    }
                    sample_records[expected_index]["predictions"].append(prediction_compact)
                    sampled_decoded_tokens += int(prediction.get("decoded_token_count", 0))
        validate_complete_records(sample_records, sample_k)
    return sample_records, sampled_decoded_tokens


def summarize_records(sample_records, sample_k, report_ks, sampled_decoded_tokens):
    total_questions = len(sample_records)
    greedy_correct = sum(record["greedy_prediction"]["is_correct"] for record in sample_records)
    greedy_tokens = sum(int(record["greedy_prediction"].get("decoded_token_count", 0)) for record in sample_records)
    metrics = {
        "greedy_acc": greedy_correct / max(total_questions, 1),
        "greedy_correct": greedy_correct,
        "greedy_average_decoded_tokens": greedy_tokens / max(total_questions, 1),
    }
    if sample_k:
        for report_k in report_ks:
            correct = sum(
                any(prediction["is_correct"] for prediction in record["predictions"][:report_k])
                for record in sample_records
            )
            metrics[f"pass@{report_k}"] = correct / max(total_questions, 1)
            metrics[f"correct@{report_k}"] = correct
        metrics["sample_average_decoded_tokens"] = sampled_decoded_tokens / max(total_questions * sample_k, 1)
        metrics["sample_total_decoded_tokens"] = sampled_decoded_tokens
    return metrics


def evaluate(model_args, data_args, training_args, test_args):
    if not model_args.ckpt_dir:
        raise ValueError("--ckpt_dir is required.")
    if test_args.formal_eval:
        strict_formal_eval_args(test_args)
    elif test_args.performance_probe:
        if test_args.max_test_samples is None or test_args.max_test_samples <= 0:
            raise ValueError("--performance_probe requires a bounded --max_test_samples value.")

    checkpoint_config = None
    if test_args.load_checkpoint_config:
        checkpoint_config = apply_checkpoint_config(
            model_args=model_args,
            training_args=training_args,
            ckpt_dir=model_args.ckpt_dir,
        )
    if not model_args.lora_init:
        raise NotImplementedError("eval.py expects --lora_init for PLaT checkpoints.")

    if not test_args.do_sample:
        test_args.k = 1
        test_args.report_ks = "1"
        test_args.sample_chunk_size = 1
    if test_args.sample_chunk_size < 1 or test_args.sample_chunk_size > test_args.k:
        raise ValueError("sample_chunk_size must be between 1 and k.")
    if test_args.independent_state_rng and test_args.sample_chunk_size != 1:
        raise ValueError("independent_state_rng currently requires sample_chunk_size=1.")
    if test_args.lazy_decode and test_args.do_sample and not test_args.independent_state_rng:
        raise ValueError("Sampled lazy decoding requires --independent_state_rng True.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if test_args.formal_eval and device.type != "cuda":
        raise RuntimeError("Formal evaluation must run on CUDA.")
    if test_args.formal_eval:
        torch.use_deterministic_algorithms(True)
    transformers.set_seed(int(test_args.eval_seed))
    training_args.seed = int(test_args.eval_seed)

    ckpt_dir = Path(model_args.ckpt_dir).resolve()
    model_path = Path(model_args.model_name_or_path).resolve()
    data_path = Path(test_args.data_path).resolve()
    config_path = ckpt_dir / "plat_config.json"
    weight_path = Path(checkpoint_weight_path(str(ckpt_dir)))
    report_ks = parse_report_ks(test_args.report_ks, test_args.k)
    output_dir = Path(training_args.output_dir).resolve()
    output_dir_preexisted = output_dir.exists()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": 1,
        "status": "running",
        "method": "plat",
        "model_representation": "plat_checkpoint",
        "source_commit": test_args.source_commit,
        "base_model": str(model_path),
        "ckpt_dir": str(ckpt_dir),
        "checkpoint_weight": str(weight_path),
        "checkpoint_weight_sha256": sha256(weight_path),
        "checkpoint_config": str(config_path),
        "checkpoint_config_sha256": sha256(config_path),
        "data_path": str(data_path),
        "data_sha256": sha256(data_path),
        "data_name": data_args.data_name,
        "split": test_args.split,
        "formal_eval": test_args.formal_eval,
        "performance_probe": test_args.performance_probe,
        "inference": {
            "prompt": "question.strip().replace('  ', ' ') with tokenizer padding left, then append bot token",
            "answer_prefix": "The answer is:",
            "batch_size": data_args.batch_size,
            "max_new_tokens": training_args.gen_eval_max_new_tokens,
            "greedy": True,
            "sample_k": test_args.k if test_args.do_sample else 0,
            "sample_chunk_size": test_args.sample_chunk_size if test_args.do_sample else 0,
            "effective_generation_batch_ceiling": data_args.batch_size * max(test_args.sample_chunk_size, 1),
            "temperature": test_args.temperature if test_args.do_sample else None,
            "top_k": test_args.top_k if test_args.do_sample else None,
            "top_p": test_args.top_p if test_args.do_sample else None,
            "seed": test_args.eval_seed,
            "report_ks": report_ks,
            "lazy_decode": test_args.lazy_decode,
            "independent_state_rng": test_args.independent_state_rng,
        },
        "plat_config": checkpoint_config,
        "method_specific": {
            "segment_mode": training_args.segment_mode,
            "fixed_token_count": training_args.fixed_token_count,
            "max_rollout_steps": training_args.max_rollout_steps,
            "state_aggregation_mode": training_args.state_aggregation_mode,
            "ema_alpha": training_args.ema_alpha,
            "remove_eos": training_args.remove_eos,
            "num_latent_for_a_step": training_args.num_latent_for_a_step,
            "decoder_context_mode": training_args.decoder_context_mode,
        },
    }
    manifest_path = output_dir / "run_manifest.json"
    if manifest_path.exists():
        existing_manifest = read_json(manifest_path)
        comparable_existing = {key: value for key, value in existing_manifest.items() if key not in {"status", "runtime"}}
        comparable_requested = {key: value for key, value in manifest.items() if key not in {"status", "runtime"}}
        if not test_args.resume or comparable_existing != comparable_requested:
            raise RuntimeError("Existing run_manifest.json does not match this exact invocation.")
    else:
        if output_dir_preexisted and any(output_dir.iterdir()):
            raise RuntimeError("Refusing to use a nonempty output_dir without run_manifest.json.")
        atomic_json(manifest_path, manifest)

    started = time.perf_counter()
    load_started = time.perf_counter()
    lora_config = build_lora_config(model_args)
    model = PLaTModel(model_args, training_args, lora_config)
    state_dict = load_state_dict(model_args.ckpt_dir)
    missing, unexpected = model.load_state_dict(state_dict, strict=True)
    model.planner.tie_weights()
    if model.decoder is not model.planner and hasattr(model.decoder, "tie_weights"):
        model.decoder.tie_weights()
    del state_dict

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        token=model_args.token,
        model_max_length=training_args.model_max_length,
        padding_side="left",
        use_fast=False,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.add_special_tokens({"pad_token": "[PAD]"})
        tokenizer.pad_token_id = model.pad_token_id
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.convert_tokens_to_ids("[PAD]")
    model.tokenizer = tokenizer

    model.to(device)
    if training_args.bf16:
        model.to(torch.bfloat16)
    model.eval()
    load_seconds = time.perf_counter() - load_started
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    logging.warning(f"Loaded checkpoint with missing={len(missing)} unexpected={len(unexpected)}")
    if missing[:10]:
        logging.warning(f"Missing keys preview: {missing[:10]}")
    if unexpected[:10]:
        logging.warning(f"Unexpected keys preview: {unexpected[:10]}")

    test_set = read_json_or_jsonl(test_args.data_path)
    if is_gpqa_dataset(data_args.data_name):
        test_set = build_gpqa_records(test_set, data_path)
    if test_args.max_test_samples is not None:
        test_set = test_set[:test_args.max_test_samples]

    questions = [get_question_text(example, data_args.data_name) for example in test_set]
    gold_answers = [get_gold_answer(example, data_args.data_name) for example in test_set]
    gold_steps = [example.get("steps", []) for example in test_set]
    base_records = [
        {
            "index": idx,
            "question": question,
            "ground_truth_answer": gold_answers[idx],
            "ground_truth_steps": gold_steps[idx],
        }
        for idx, question in enumerate(questions)
    ]

    logging.warning(
        f"Total examples: {len(questions)} | batch size: {data_args.batch_size} | "
        f"k: {test_args.k} | sample chunk: {test_args.sample_chunk_size} | sample: {test_args.do_sample}"
    )
    question_batches = build_question_batches(
        questions=questions,
        tokenizer=tokenizer,
        model=model,
        training_args=training_args,
        batch_size=data_args.batch_size,
        device=device,
    )

    generation_started = time.perf_counter()
    greedy_path = output_dir / "greedy.json"
    if greedy_path.exists():
        if not test_args.resume:
            raise RuntimeError(f"Refusing to overwrite {greedy_path}. Pass --resume to continue.")
        greedy_payload = read_json(greedy_path)
        greedy_records = greedy_payload["records"]
    else:
        greedy_started = time.perf_counter()
        greedy_records_by_generation, greedy_tokens_by_generation, greedy_total_tokens = generate_prediction_records(
            model=model,
            question_batches=question_batches,
            gold_answers=gold_answers,
            data_name=data_args.data_name,
            training_args=training_args,
            test_args=test_args,
            chunk_start=0,
            chunk_count=1,
            do_sample=False,
        )
        greedy_records = greedy_records_by_generation[0]
        atomic_json(
            greedy_path,
            {
                "seconds": time.perf_counter() - greedy_started,
                "total_decoded_tokens": greedy_total_tokens,
                "decoded_tokens_by_generation": greedy_tokens_by_generation,
                "records": greedy_records,
            },
        )

    round_dir = output_dir / "sample_rounds"
    round_dir.mkdir(exist_ok=True)
    if test_args.do_sample:
        completed = completed_sample_count(round_dir, test_args.k, test_args.sample_chunk_size)
        if completed and not test_args.resume:
            raise RuntimeError("Sample progress exists. Pass --resume to continue.")
        if completed:
            previous_start = ((completed - 1) // test_args.sample_chunk_size) * test_args.sample_chunk_size
            previous_count = completed - previous_start
            _, previous_rng_path = sample_chunk_paths(round_dir, previous_start, previous_count)
            rng_state = torch.load(previous_rng_path, map_location="cpu")
            torch.set_rng_state(rng_state["cpu"])
            if device.type == "cuda":
                torch.cuda.set_rng_state_all(rng_state["cuda"])
        else:
            transformers.set_seed(int(test_args.eval_seed))

        for chunk_start in tqdm(
            range(completed, test_args.k, test_args.sample_chunk_size),
            desc=f"{data_args.data_name} sampling chunks",
        ):
            chunk_count = min(test_args.sample_chunk_size, test_args.k - chunk_start)
            chunk_started = time.perf_counter()
            records_by_generation, decoded_tokens_by_generation, decoded_token_total = generate_prediction_records(
                model=model,
                question_batches=question_batches,
                gold_answers=gold_answers,
                data_name=data_args.data_name,
                training_args=training_args,
                test_args=test_args,
                chunk_start=chunk_start,
                chunk_count=chunk_count,
                do_sample=True,
            )
            payload_path, rng_path = sample_chunk_paths(round_dir, chunk_start, chunk_count)
            atomic_json(
                payload_path,
                {
                    "start": chunk_start,
                    "count": chunk_count,
                    "seconds": time.perf_counter() - chunk_started,
                    "total_decoded_tokens": decoded_token_total,
                    "decoded_tokens_by_generation": decoded_tokens_by_generation,
                    "records_by_generation": records_by_generation,
                },
            )
            rng_payload = {"cpu": torch.get_rng_state()}
            if device.type == "cuda":
                rng_payload["cuda"] = torch.cuda.get_rng_state_all()
            atomic_torch_save(rng_path, rng_payload)

    generation_seconds = time.perf_counter() - generation_started
    sample_records, sampled_decoded_tokens = materialize_records(
        base_records=base_records,
        greedy_records=greedy_records,
        round_dir=round_dir,
        sample_k=test_args.k if test_args.do_sample else 0,
        sample_chunk_size=test_args.sample_chunk_size,
    )
    metrics = summarize_records(
        sample_records=sample_records,
        sample_k=test_args.k if test_args.do_sample else 0,
        report_ks=report_ks,
        sampled_decoded_tokens=sampled_decoded_tokens,
    )

    runtime = {
        "model_load_seconds": load_seconds,
        "generation_seconds_this_process": generation_seconds,
        "end_to_end_seconds_this_process": time.perf_counter() - started,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": str(device),
    }
    if device.type == "cuda":
        runtime["gpu"] = torch.cuda.get_device_name()
        runtime["peak_cuda_memory_bytes"] = torch.cuda.max_memory_allocated()

    output_data = {
        "manifest": manifest,
        "metrics": metrics,
        "runtime": runtime,
        "total_samples": len(sample_records),
        "results": sample_records,
    }
    output_filename = test_args.output_filename or f"plat_eval_{data_args.data_name}_summary.json"
    output_path = output_dir / output_filename
    atomic_json(output_path, output_data)
    atomic_json(output_dir / "summary.json", {"metrics": metrics, "runtime": runtime})
    manifest["status"] = "complete"
    manifest["runtime"] = runtime
    atomic_json(manifest_path, manifest)

    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"Results saved to: {output_path}")
    return metrics


if __name__ == "__main__":
    parser = transformers.HfArgumentParser((ModelArguments, DataArguments, TrainingArguments, TestArguments))
    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        model_args, data_args, training_args, test_args = parser.parse_json_file(
            json_file=os.path.abspath(sys.argv[1])
        )
    else:
        model_args, data_args, training_args, test_args = parser.parse_args_into_dataclasses()
    evaluate(model_args, data_args, training_args, test_args)
