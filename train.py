import copy
import hashlib
import logging
import os
import re
import random
import time
import sys
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence
import torch
import json
import transformers
from torch.utils.data import DataLoader, Dataset, IterableDataset, SequentialSampler
from transformers import Trainer
from transformers.trainer_pt_utils import LengthGroupedSampler
from transformers.trainer_utils import seed_worker
from safetensors.torch import load_file
from tqdm import tqdm
from math import ceil
from peft import PeftModel, LoraConfig, TaskType, get_peft_model
from datasets import load_dataset
from functools import partial
from tqdm import tqdm
from src.model import (
    PLaTModel,
    ModelArguments,
    DataArguments,
    TrainingArguments,
    freeze_model
)
from src.segment_policies import FixedTokenSegmentPolicy, StepSegmentPolicy
from src.openr1_data import read_json_or_jsonl, split_openr1_rows
from src.answer_judge import compare_answers_for_dataset
import json


def _to_scalar(x):
    import torch
    if x is None:
        return None
    if isinstance(x, torch.Tensor):

        return x.detach().float().mean().item()

    return float(x)
def read_json(file_path):
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            data = json.load(file)
            return data
    except Exception as e:
        print(f"Failed to read JSON file: {e}")
        return None

def adapt_high_math_eval_rows(rows):
    adapted = []
    skipped = 0
    for row in rows:
        question = str(row.get("problem", row.get("question", ""))).strip()
        answer = str(row.get("answer", "")).strip()
        solution = str(row.get("solution", "")).strip()
        if not question or not answer:
            skipped += 1
            continue
        adapted.append({
            "question": question,
            "steps": [solution] if solution else [],
            "answer": answer,
        })
    return adapted, skipped

def adapt_all_openr1_rows(rows, unbox_final_cot_answer: bool = True):
    from src.openr1_data import adapt_openr1_row

    adapted = []
    skipped = 0
    for row in rows:
        example = adapt_openr1_row(
            row,
            unbox_final_cot_answer=unbox_final_cot_answer,
        )
        if example is None:
            skipped += 1
            continue
        adapted.append(example)
    return adapted, skipped
IGNORE_INDEX = -100

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)


class TokenBudgetBatchSampler(torch.utils.data.Sampler):

    def __init__(
        self,
        lengths: Sequence[int],
        max_padded_segments_per_micro_batch: int,
        seed: int,
        max_micro_batch_size: int = 0,
        grouping_window_size: int = 0,
        drop_last: bool = False,
    ):
        if max_padded_segments_per_micro_batch <= 0:
            raise ValueError("max_padded_segments_per_micro_batch must be positive.")
        self.lengths = [max(1, int(length)) for length in lengths]
        self.max_padded_segments_per_micro_batch = int(max_padded_segments_per_micro_batch)
        self.seed = int(seed)
        self.max_micro_batch_size = int(max_micro_batch_size) if max_micro_batch_size else 0
        self.drop_last = bool(drop_last)
        if grouping_window_size and grouping_window_size > 0:
            self.grouping_window_size = int(grouping_window_size)
        else:
            size_hint = self.max_micro_batch_size if self.max_micro_batch_size > 0 else 8
            self.grouping_window_size = max(1024, size_hint * 128)

    def _ordered_indices(self):
        indices = list(range(len(self.lengths)))
        rng = random.Random(self.seed)
        rng.shuffle(indices)
        ordered = []
        for start in range(0, len(indices), self.grouping_window_size):
            chunk = indices[start:start + self.grouping_window_size]
            chunk.sort(key=lambda idx: self.lengths[idx], reverse=True)
            ordered.extend(chunk)
        return ordered

    def _make_batches(self):
        batches = []
        current = []
        current_max_len = 0
        max_count = self.max_micro_batch_size if self.max_micro_batch_size > 0 else len(self.lengths)

        for idx in self._ordered_indices():
            length = self.lengths[idx]
            next_count = len(current) + 1
            next_max_len = max(current_max_len, length)
            next_cost = next_count * next_max_len
            exceeds_count = next_count > max_count
            exceeds_budget = next_cost > self.max_padded_segments_per_micro_batch

            if current and (exceeds_count or exceeds_budget):
                batches.append(current)
                current = []
                current_max_len = 0

            current.append(idx)
            current_max_len = max(current_max_len, length)

            if len(current) >= max_count:
                batches.append(current)
                current = []
                current_max_len = 0

        if current and not self.drop_last:
            batches.append(current)
        return batches

    def __iter__(self):
        yield from self._make_batches()

    def __len__(self):
        return len(self._make_batches())

    def summary(self):
        batches = self._make_batches()
        if not batches:
            return {
                "num_batches": 0,
                "avg_micro_batch_size": 0.0,
                "max_padded_cost": 0,
                "over_budget_singletons": 0,
            }
        costs = [len(batch) * max(self.lengths[idx] for idx in batch) for batch in batches]
        sizes = [len(batch) for batch in batches]
        over_budget_singletons = sum(
            1
            for batch, cost in zip(batches, costs)
            if cost > self.max_padded_segments_per_micro_batch and len(batch) == 1
        )
        return {
            "num_batches": len(batches),
            "avg_micro_batch_size": sum(sizes) / len(sizes),
            "min_micro_batch_size": min(sizes),
            "max_micro_batch_size": max(sizes),
            "max_padded_cost": max(costs),
            "over_budget_singletons": over_budget_singletons,
        }


class CustomTrainer(Trainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if getattr(self.args, "use_token_budget_batching", False):


            self.model_accepts_loss_kwargs = True

    def _use_token_budget_batching(self) -> bool:
        return bool(getattr(self.args, "use_token_budget_batching", False))

    def _get_token_budget_batch_sampler(self, train_dataset):
        if not hasattr(train_dataset, "length_grouping_lengths"):
            raise ValueError("Token-budget batching requires dataset.length_grouping_lengths.")
        if self.args.world_size != 1:
            raise ValueError("Token-budget batching is currently implemented for single-GPU training only.")
        lengths = list(train_dataset.length_grouping_lengths)
        if len(lengths) != len(train_dataset):
            raise ValueError(
                "length_grouping_lengths must match train_dataset length: "
                f"{len(lengths)} != {len(train_dataset)}"
            )
        sampler = TokenBudgetBatchSampler(
            lengths=lengths,
            max_padded_segments_per_micro_batch=int(self.args.max_padded_segments_per_micro_batch),
            seed=int(self.args.seed),
            max_micro_batch_size=int(self.args.token_budget_max_micro_batch_size),
            grouping_window_size=int(self.args.token_budget_grouping_window_size),
            drop_last=bool(self.args.dataloader_drop_last),
        )
        if self.is_world_process_zero():
            logging.warning("Token-budget batch sampler summary: %s", sampler.summary())
        return sampler

    def get_train_dataloader(self) -> DataLoader:
        if not self._use_token_budget_batching():
            return super().get_train_dataloader()
        if self.train_dataset is None:
            raise ValueError("Trainer: training requires a train_dataset.")
        if isinstance(self.train_dataset, IterableDataset):
            raise ValueError("Token-budget batching requires a sized map-style dataset.")

        data_collator = self._get_collator_with_removed_columns(
            self.data_collator,
            description="Training",
        )
        dataloader_params = {
            "batch_sampler": self._get_token_budget_batch_sampler(self.train_dataset),
            "collate_fn": data_collator,
            "num_workers": self.args.dataloader_num_workers,
            "pin_memory": self.args.dataloader_pin_memory,
            "persistent_workers": self.args.dataloader_persistent_workers,
            "worker_init_fn": partial(
                seed_worker,
                num_workers=self.args.dataloader_num_workers,
                rank=self.args.process_index,
            ),
        }
        if self.args.dataloader_num_workers > 0:
            dataloader_params["prefetch_factor"] = self.args.dataloader_prefetch_factor
        return self.accelerator.prepare(DataLoader(self.train_dataset, **dataloader_params))

    def get_eval_dataloader(self, eval_dataset: Optional[Dataset] = None) -> DataLoader:
        if not getattr(self.args, "group_by_length", False):
            return super().get_eval_dataloader(eval_dataset)

        eval_dataset = eval_dataset if eval_dataset is not None else self.eval_dataset
        if eval_dataset is None:
            raise ValueError("Trainer: evaluation requires an eval_dataset.")

        data_collator = self._get_collator_with_removed_columns(
            self.data_collator,
            description="Evaluation",
        )
        dataloader_params = {
            "batch_size": self.args.eval_batch_size,
            "collate_fn": data_collator,
            "num_workers": self.args.dataloader_num_workers,
            "pin_memory": self.args.dataloader_pin_memory,
            "persistent_workers": self.args.dataloader_persistent_workers,
        }
        if not isinstance(eval_dataset, IterableDataset):
            dataloader_params["sampler"] = SequentialSampler(eval_dataset)
            dataloader_params["drop_last"] = self.args.dataloader_drop_last
        if self.args.dataloader_num_workers > 0:
            dataloader_params["prefetch_factor"] = self.args.dataloader_prefetch_factor

        return self.accelerator.prepare(DataLoader(eval_dataset, **dataloader_params))

    def _get_train_sampler(self, train_dataset: Optional[Dataset] = None) -> Optional[torch.utils.data.Sampler]:
        if self._use_token_budget_batching():
            return None
        if train_dataset is None:
            train_dataset = self.train_dataset

        if (
            getattr(self.args, "group_by_length", False)
            and train_dataset is not None
            and hasattr(train_dataset, "length_grouping_lengths")
        ):
            lengths = train_dataset.length_grouping_lengths
            if len(lengths) != len(train_dataset):
                raise ValueError(
                    "length_grouping_lengths must match train_dataset length: "
                    f"{len(lengths)} != {len(train_dataset)}"
                )
            generator = torch.Generator()
            generator.manual_seed(int(self.args.seed))
            return LengthGroupedSampler(
                self.args.train_batch_size * self.args.gradient_accumulation_steps,
                lengths=lengths,
                generator=generator,
            )

        return super()._get_train_sampler(train_dataset)

    def get_batch_samples(self, epoch_iterator, num_batches, device):
        if not self._use_token_budget_batching():
            return super().get_batch_samples(epoch_iterator, num_batches, device)

        batch_samples = []
        for _ in range(num_batches):
            try:
                batch_samples.append(next(epoch_iterator))
            except StopIteration:
                break

        num_items_in_batch = None
        if batch_samples:
            num_items_in_batch = sum(
                batch["segment_attention_mask"].sum()
                for batch in batch_samples
            )
            if self.args.average_tokens_across_devices:
                num_items_in_batch = self.accelerator.gather(num_items_in_batch).sum()
            if torch.is_tensor(num_items_in_batch):
                num_items_in_batch = num_items_in_batch.to(device)
        return batch_samples, num_items_in_batch

    def _save(self, output_dir=None, state_dict=None):
        result = super()._save(output_dir=output_dir, state_dict=state_dict)
        raw_model = self.model.module if hasattr(self.model, "module") else self.model
        if self.is_world_process_zero() and hasattr(raw_model, "save_plat_config"):
            raw_model.save_plat_config(output_dir or self.args.output_dir)
        return result

    def _decode_ids_for_log(self, token_ids, model):
        tokenizer = self.processing_class
        filtered_ids = []
        for token_id in token_ids:
            token_id = int(token_id)
            if token_id in {model.pad_token_id, model.bot_id, model.eot_id}:
                continue
            if tokenizer.eos_token_id is not None and token_id == tokenizer.eos_token_id:
                continue
            filtered_ids.append(token_id)
        return tokenizer.decode(filtered_ids, skip_special_tokens=False).strip()

    def _write_train_debug_log(self, model, inputs, step):
        if not self.is_world_process_zero():
            return
        if getattr(self, "_last_train_debug_step", None) == step:
            return

        raw_model = model.module if hasattr(model, "module") else model

        encoder_input_ids = inputs["encoder_input_ids"].detach().cpu()
        with torch.no_grad():
            latent_logs = raw_model.debug_teacher_forced_segments(
                encoder_input_ids=inputs["encoder_input_ids"],
                segment_input_ids=inputs["segment_input_ids"],
                encoder_attention_mask=inputs["encoder_attention_mask"],
                segment_attention_mask=inputs["segment_attention_mask"],
                num_segments=inputs["num_segments"],
            )
        records = []

        for sample_idx in range(encoder_input_ids.size(0)):
            input_text = self._decode_ids_for_log(encoder_input_ids[sample_idx].tolist(), raw_model)
            records.append(
                {
                    "sample_idx_in_batch": sample_idx,
                    "input_text": input_text,
                    "latent_records": latent_logs[sample_idx],
                }
            )

        os.makedirs(self.args.output_dir, exist_ok=True)
        log_path = os.path.join(self.args.output_dir, "train_debug_log.jsonl")
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "global_step": int(step),
                        "records": records,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
        self._last_train_debug_step = step

    def _write_train_text_log(self, model, inputs, outputs, step):
        if not self.is_world_process_zero():
            return
        if getattr(self, "_last_train_text_log_step", None) == step:
            return

        raw_model = model.module if hasattr(model, "module") else model
        sample_inputs = {}
        for key in ("encoder_input_ids", "segment_input_ids", "encoder_attention_mask", "segment_attention_mask", "num_segments"):
            sample_inputs[key] = inputs[key][:1]

        with torch.no_grad():
            step_logs = raw_model.debug_train_text_segments(**sample_inputs)

        question = self._decode_ids_for_log(sample_inputs["encoder_input_ids"][0].detach().cpu().tolist(), raw_model)
        loss = outputs["loss"]
        loss_value = loss.detach().float().item() if isinstance(loss, torch.Tensor) else float(loss)

        os.makedirs(self.args.output_dir, exist_ok=True)
        log_path = os.path.join(self.args.output_dir, self.args.train_text_log_filename)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"\n\n\n{'=' * 20} [TRAIN] PLAT FORWARD PASS {'=' * 20}\n")
            f.write(f"[TRAIN] Global step: {int(step)}\n")
            f.write(
                f"[TRAIN] Batch size: {inputs['encoder_input_ids'].size(0)}, "
                f"Num target steps(sample0): {int(sample_inputs['num_segments'][0].item())}, "
                f"num_latent_for_a_step: {raw_model.num_latent_for_a_step}, "
                f"segment_mode: {raw_model.segment_mode}, "
                f"fixed_token_count: {raw_model.fixed_token_count}, "
                f"state_aggregation_mode: {raw_model.state_aggregation_mode}, "
                f"ema_alpha: {raw_model.ema_alpha}, "
                f"latent_history_noise_std: {raw_model.latent_history_noise_std}, "
                f"decoder_context_mode: {raw_model.decoder_context_mode}\n"
            )
            f.write(f"[TRAIN] [Question]: {question}\n")

            for record in step_logs:
                f.write(f"\n[TRAIN] --- Decoding Step {record['step_idx']} ---\n")
                f.write(f"[TRAIN] Loss Decode @ Step {record['step_idx']}: {record['loss']:.6f}\n")
                f.write(f"  Target: {record['target_text']}\n")
                f.write(f"  Pred  : {record['pred_text']}\n")

            f.write(f"\n[TRAIN] --- Final Losses ---\n")
            f.write(f"[TRAIN] Total Loss: {loss_value:.6f}\n")
            f.write(f"{'=' * 50}\n")

        self._last_train_text_log_step = step

    def compute_loss(self, model, inputs, num_items_in_batch):

        step = self.state.global_step

        total_steps = self.state.max_steps
        if total_steps is None or total_steps <= 0:
            batch_size = self.args.per_device_train_batch_size
            gradient_accumulation_steps = self.args.gradient_accumulation_steps
            num_epochs = self.args.num_train_epochs
            dataset_size = len(self.train_dataset)
            effective_batch_size = batch_size * self.args.world_size * gradient_accumulation_steps
            total_steps = ceil(dataset_size / effective_batch_size) * num_epochs


        inputs["step_ratio"] = step / max(total_steps, 1)
        inputs["step"] = step

        outputs = model(**inputs)
        raw_loss = outputs["loss"]
        loss = raw_loss
        if self._use_token_budget_batching():
            if num_items_in_batch is None:
                raise RuntimeError("Token-budget batching requires num_items_in_batch for correct loss scaling.")
            valid_token_count = outputs.get("valid_token_count")
            if valid_token_count is None:
                raise RuntimeError("Model output must include valid_token_count for token-budget batching.")
            if not torch.is_tensor(valid_token_count):
                valid_token_count = torch.tensor(valid_token_count, device=raw_loss.device, dtype=raw_loss.dtype)
            valid_token_count = valid_token_count.to(device=raw_loss.device, dtype=raw_loss.dtype)
            denom = num_items_in_batch.to(device=raw_loss.device, dtype=raw_loss.dtype).clamp_min(1)
            loss = raw_loss * (valid_token_count / denom)

        loss_for_log = raw_loss.detach() if isinstance(raw_loss, torch.Tensor) else raw_loss
        if step % self.args.logging_steps == 0:
            logs = {
                "loss": _to_scalar(loss_for_log),
                "segment_loss": _to_scalar(outputs.get("segment_loss")),
            }
            if self._use_token_budget_batching():
                logs["weighted_loss"] = _to_scalar(loss.detach())
                logs["valid_tokens"] = _to_scalar(outputs.get("valid_token_count"))
            if not hasattr(self, "is_global_zero") or self.is_global_zero:
                self.log(logs)
                if self.args.train_debug_log:
                    self._write_train_debug_log(model, inputs, step)
                if self.args.train_text_log and step % self.args.train_text_log_interval == 0:
                    self._write_train_text_log(model, inputs, outputs, step)


        return loss

    def log(self, logs, start_time=None):
        if self.state.global_step is not None:
            for k, v in logs.items():
                super().log({k: v})

    def _normalize_text(self, text: str) -> str:
        return re.sub(r"\s+", " ", str(text).strip()).lower()

    def _compute_step_match(self, gold_segments, pred_text: str) -> float:
        pred_segments = [seg.strip() for seg in pred_text.split("\n") if seg.strip()]
        pred_steps = [
            self._normalize_text(seg)
            for seg in pred_segments
            if "the answer is:" not in self._normalize_text(seg)
        ]
        gold_steps = [self._normalize_text(seg) for seg in gold_segments[:-1]]
        denom = max(len(gold_steps), len(pred_steps), 1)
        matched = 0
        for gold_step, pred_step in zip(gold_steps, pred_steps):
            if gold_step == pred_step:
                matched += 1
        return matched / denom

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        eval_dataset = eval_dataset if eval_dataset is not None else self.eval_dataset
        if eval_dataset is None:
            return {}

        dataloader = self.get_eval_dataloader(eval_dataset)
        model = self.model
        was_training = model.training
        model.eval()

        total_loss = 0.0
        total_batches = 0

        for inputs in dataloader:
            prepared_inputs = self._prepare_inputs(inputs)
            with torch.no_grad():
                outputs = model(**prepared_inputs)
            total_loss += float(outputs["loss"].detach().float().item())
            total_batches += 1


        if torch.distributed.is_available() and torch.distributed.is_initialized():
            device = next(model.parameters()).device
            loss_stats = torch.tensor(
                [total_loss, float(total_batches)],
                dtype=torch.float64,
                device=device,
            )
            torch.distributed.all_reduce(loss_stats, op=torch.distributed.ReduceOp.SUM)
            total_loss = float(loss_stats[0].item())
            total_batches = int(loss_stats[1].item())

        metrics = {
            f"{metric_key_prefix}_loss": total_loss / max(total_batches, 1),
        }

        if self.is_world_process_zero():
            raw_model = model.module if hasattr(model, "module") else model
            fixed_mode = raw_model.segment_mode == "fixed_token"
            total_step_match = 0.0
            total_answer_correct = 0
            total_gen_examples = 0
            gen_eval_limit = min(len(eval_dataset), self.args.gen_eval_num_samples)
            eval_logs = []
            gen_batch_size = self.args.per_device_eval_batch_size

            for batch_start in range(0, gen_eval_limit, gen_batch_size):
                batch_end = min(batch_start + gen_batch_size, gen_eval_limit)
                batch_instances = [eval_dataset[idx] for idx in range(batch_start, batch_end)]
                batch_inputs = self.data_collator(batch_instances)
                prepared_inputs = self._prepare_inputs(batch_inputs)

                with torch.no_grad():
                    gen_outputs = model.inf(
                        encoder_input_ids=prepared_inputs["encoder_input_ids"],
                        encoder_attention_mask=prepared_inputs["encoder_attention_mask"],
                        max_new_tokens=self.args.gen_eval_max_new_tokens,
                        do_sample=False,
                    )

                for local_idx, pred_text in enumerate(gen_outputs["pred_text"]):
                    sample_idx = batch_start + local_idx
                    gold_segments = eval_dataset.segments[sample_idx]
                    gold_answer = eval_dataset.answers[sample_idx]
                    step_match = None if fixed_mode else self._compute_step_match(gold_segments, pred_text)
                    if "openr1" in eval_dataset.data_name.lower():
                        answer_correct = compare_answers_for_dataset(
                            pred_text,
                            gold_answer,
                            data_name=eval_dataset.data_name,
                        )
                    else:
                        answer_correct = extract_answer_number(pred_text, require_prefix=True) == extract_answer_number(gold_answer, require_prefix=True)
                    if step_match is not None:
                        total_step_match += step_match
                    if answer_correct:
                        total_answer_correct += 1
                    eval_logs.append({
                        "sample_idx": sample_idx,
                        "question": eval_dataset.questions[sample_idx],
                        "gold_segments": gold_segments,
                        "gold_answer": gold_answer,
                        "pred_text": pred_text,
                        "step_match": step_match,
                        "answer_correct": answer_correct,
                        "state_decodes": gen_outputs["state_decodes"][local_idx],
                    })
                    total_gen_examples += 1

            if not fixed_mode:
                metrics[f"{metric_key_prefix}_step_match_acc"] = (
                    total_step_match / max(total_gen_examples, 1)
                )
            metrics[f"{metric_key_prefix}_answer_acc"] = (
                total_answer_correct / max(total_gen_examples, 1)
            )
            os.makedirs(self.args.output_dir, exist_ok=True)
            with open(os.path.join(self.args.output_dir, "eval_gen_log.json"), "w", encoding="utf-8") as f:
                json.dump({"metrics": metrics, "samples": eval_logs}, f, ensure_ascii=False, indent=2)

        if torch.distributed.is_available() and torch.distributed.is_initialized():
            metrics_payload = [metrics if self.is_world_process_zero() else None]
            torch.distributed.broadcast_object_list(metrics_payload, src=0)
            metrics = metrics_payload[0]

        if was_training:
            model.train()
        self.log(metrics)
        return metrics

def _tokenize_fn(strings: Sequence[str], tokenizer: transformers.PreTrainedTokenizer, max_length: int = 256) -> Dict:
    tokenized_list = [
        tokenizer(
            text,
            return_tensors="pt",
            padding="longest",
            max_length=max_length,
            truncation=True,
            return_attention_mask=False
        )
        for text in strings
    ]
    input_ids = labels = [tokenized.input_ids[0] for tokenized in tokenized_list]
    input_ids_lens = labels_lens = [
        tokenized.input_ids.ne(tokenizer.pad_token_id).sum().item() for tokenized in tokenized_list
    ]
    return dict(
        input_ids=input_ids,
        labels=labels,
        input_ids_lens=input_ids_lens,
        labels_lens=labels_lens,
    )

def extract_answer_number(sentence: str, require_prefix: bool = False) -> float:
    sentence = str(sentence).replace(',', '')
    answer_region = sentence
    if require_prefix:
        match = re.search(r"the answer is:\s*(.*)", sentence, flags=re.IGNORECASE | re.DOTALL)
        if match is None:
            return float('inf')
        answer_region = match.group(1)

    pred = [s for s in re.findall(r'-?\d+\.?\d*', answer_region)]
    if not pred:
        return float('inf')

    pred_answer = float(pred[0]) if require_prefix else float(pred[-1])

    if isinstance(pred_answer, str):
        try:
            pred_answer = float(pred_answer)
        except ValueError:
            pred_answer = float('inf')
    return pred_answer

def _source_content_max_length(training_args) -> int:
    reserved_tokens = 1
    if not training_args.remove_eos:
        reserved_tokens += 1
    return max(1, training_args.question_max_length - reserved_tokens)

def train():
    parser = transformers.HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        model_args, data_args, training_args = parser.parse_json_file(
            json_file=os.path.abspath(sys.argv[1])
        )
    else:
        model_args, data_args, training_args = parser.parse_args_into_dataclasses()


    lora_config = None
    if model_args.lora_init:
        task_type = TaskType.CAUSAL_LM
        if any(name in model_args.model_name_or_path.lower() for name in ["llama", "mistral", "falcon", "qwen"]):
            target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"]
        elif any(name in model_args.model_name_or_path.lower() for name in ["phi"]):
            target_modules = ["q_proj", "k_proj", "v_proj", "dense", "fc1", "fc2"]
        elif any(name in model_args.model_name_or_path.lower() for name in ["gpt2", "gsm-cot"]):
            target_modules = ["c_attn", "c_proj", 'c_fc']
        else:
            raise ValueError(f"Only support LLAMA, Mistral, Falcon, Phi-2, but got {model_args.model_name_or_path}.")

        lora_config = LoraConfig(
            task_type=task_type,
            inference_mode=False,
            r=model_args.lora_r,
            lora_alpha=model_args.lora_alpha,
            lora_dropout=model_args.lora_dropout,
            target_modules=target_modules,
            init_lora_weights=True,
        )
    elif training_args.use_lora:
        task_type = TaskType.CAUSAL_LM
        if any(name in model_args.model_name_or_path.lower() for name in ["llama", "mistral", "falcon", "qwen"]):
            target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"]
        elif any(name in model_args.model_name_or_path.lower() for name in ["phi"]):
            target_modules = ["q_proj", "k_proj", "v_proj", "dense", "fc1", "fc2"]
        elif any(name in model_args.model_name_or_path.lower() for name in ["gpt2", "gsm-cot"]):
            target_modules = ["c_attn", "c_proj", "c_fc"]
        else:
            raise ValueError(f"Only support LLAMA, Mistral, Falcon, Phi-2, but got {model_args.model_name_or_path}.")

        lora_config = LoraConfig(
            task_type=task_type,
            inference_mode=False,
            r=model_args.lora_r,
            lora_alpha=model_args.lora_alpha,
            lora_dropout=model_args.lora_dropout,
            target_modules=target_modules,
        )


    model = PLaTModel(model_args, training_args, lora_config)
    tokenizer = transformers.AutoTokenizer.from_pretrained(
            model_args.model_name_or_path,
            token=model_args.token,
            cache_dir=training_args.cache_dir,
            model_max_length=training_args.model_max_length,
            padding_side="right",
            use_fast=False,
        )

    if tokenizer.pad_token_id is None:
        tokenizer.add_special_tokens({'pad_token': '[PAD]'})
        tokenizer.pad_token_id = model.pad_token_id
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.convert_tokens_to_ids('[PAD]')

    def preprocess(
        sources: Sequence[str],
        segments_list: Sequence[Sequence],
        tokenizer: transformers.PreTrainedTokenizer,
        bot_id: int,
    ) -> Dict:
        print("Tokenizing inputs... This may take some time...")
        sources_id = _tokenize_fn(
            sources,
            tokenizer,
            max_length=_source_content_max_length(training_args),
        )["input_ids"]


        if not training_args.remove_eos:
            sources_id = [torch.tensor(x.numpy().tolist() + [tokenizer.eos_token_id], dtype=torch.long) for x in sources_id]

        sources_id = [torch.tensor(x.numpy().tolist() + [bot_id], dtype=torch.long) for x in sources_id]

        segment_input_ids = []
        for segments in segments_list:
            if isinstance(segments, torch.Tensor):
                segment_input_ids.append(segments.to(dtype=torch.long))
                continue
            tokenized_segments = []
            for segment in segments:
                if isinstance(segment, torch.Tensor):
                    tokenized_segments.append(segment.to(dtype=torch.long))
                    continue
                segment_ids = tokenizer(
                    segment,
                    return_tensors="pt",
                    truncation=True,
                    max_length=256,
                    add_special_tokens=False,
                    return_attention_mask=False,
                ).input_ids[0]
                if (
                    tokenizer.bos_token_id is not None
                    and len(segment_ids) > 0
                    and segment_ids[0].item() == tokenizer.bos_token_id
                ):
                    segment_ids = segment_ids[1:]
                segment_ids = torch.tensor(
                    segment_ids.tolist() + [tokenizer.eos_token_id],
                    dtype=torch.long,
                )
                tokenized_segments.append(segment_ids)
            segment_input_ids.append(tokenized_segments)

        return dict(
            encoder_input_ids=sources_id,
            segment_input_ids=segment_input_ids,
        )

    def _segment_lengths_for_grouping(segments, pad_token_id: int):
        if isinstance(segments, torch.Tensor):
            if segments.dim() == 1:
                return [int(segments.ne(pad_token_id).sum().item())]
            return [
                int(segment.ne(pad_token_id).sum().item())
                for segment in segments
            ]

        lengths = []
        for segment in segments:
            if isinstance(segment, torch.Tensor):
                lengths.append(int(segment.ne(pad_token_id).sum().item()))
            else:
                lengths.append(len(segment))
        return lengths

    def _sample_length_for_grouping(encoder_input_ids, segments, pad_token_id: int, key: str) -> int:
        key = str(key).lower()
        encoder_len = int(encoder_input_ids.ne(pad_token_id).sum().item())
        segment_lengths = _segment_lengths_for_grouping(segments, pad_token_id)
        num_segments = len(segment_lengths)
        decoder_tokens = sum(segment_lengths)
        max_segment_len = max(segment_lengths, default=0)

        if key == "num_segments":
            value = num_segments
        elif key == "decoder_tokens":
            value = decoder_tokens
        elif key == "token_cost":
            value = encoder_len + num_segments * max_segment_len
        elif key == "encoder_plus_segments":
            value = encoder_len + num_segments
        else:
            raise ValueError(
                "plat_length_group_key must be one of "
                "'num_segments', 'decoder_tokens', 'token_cost', or "
                f"'encoder_plus_segments', got {training_args.plat_length_group_key!r}."
            )

        return max(1, int(value))

    def _compute_length_grouping_lengths(data_dict: Dict, pad_token_id: int):
        return [
            _sample_length_for_grouping(
                encoder_input_ids=encoder_input_ids,
                segments=segments,
                pad_token_id=pad_token_id,
                key=training_args.plat_length_group_key,
            )
            for encoder_input_ids, segments in zip(
                data_dict["encoder_input_ids"],
                data_dict["segment_input_ids"],
            )
        ]

    def _log_length_grouping_summary(split_name: str, lengths):
        if not getattr(training_args, "group_by_length", False) or not lengths:
            return
        sorted_lengths = sorted(lengths)
        n = len(sorted_lengths)
        def pct(p):
            idx = min(n - 1, max(0, int(round((n - 1) * p))))
            return sorted_lengths[idx]
        logging.warning(
            "Length-grouped sampling summary for %s: key=%s n=%s min=%s p50=%s p95=%s p99=%s max=%s",
            split_name,
            training_args.plat_length_group_key,
            n,
            sorted_lengths[0],
            pct(0.50),
            pct(0.95),
            pct(0.99),
            sorted_lengths[-1],
        )

    def _dataset_cache_file(split_name: str, data_path: Optional[str], tokenizer, bot_id: int) -> Optional[str]:
        if not training_args.dataset_cache_dir:
            return None

        abs_data_path = os.path.abspath(data_path) if data_path else ""
        data_stat = os.stat(abs_data_path) if abs_data_path and os.path.exists(abs_data_path) else None
        cache_payload = {
            "version": "plat_dataset_cache_v1",
            "split": split_name,
            "data_name": data_args.data_name,
            "data_path": abs_data_path,
            "data_size": data_stat.st_size if data_stat else None,
            "data_mtime_ns": data_stat.st_mtime_ns if data_stat else None,
            "tokenizer": getattr(tokenizer, "name_or_path", model_args.model_name_or_path),
            "model_max_length": training_args.model_max_length,
            "max_token_num": training_args.max_token_num,
            "max_rollout_steps": training_args.max_rollout_steps,
            "question_max_length": training_args.question_max_length,
            "remove_eos": training_args.remove_eos,
            "exp_mode": training_args.exp_mode,
            "exp_data_num": training_args.exp_data_num,
            "bot_id": bot_id,
            "segment_mode": training_args.segment_mode,
            "fixed_token_count": training_args.fixed_token_count,
            "openr1_eval_modulo": training_args.openr1_eval_modulo,
            "openr1_eval_bucket": training_args.openr1_eval_bucket,
            "openr1_unbox_final_cot_answer": training_args.openr1_unbox_final_cot_answer,
            "openr1_use_full_train": training_args.openr1_use_full_train,
            "external_eval_data_path": os.path.abspath(training_args.external_eval_data_path) if training_args.external_eval_data_path else "",
            "external_eval_data_name": training_args.external_eval_data_name,
        }
        cache_key = hashlib.sha1(json.dumps(cache_payload, sort_keys=True).encode("utf-8")).hexdigest()
        return os.path.join(training_args.dataset_cache_dir, f"{split_name}_{cache_key}.pt")

    def _wait_for_cache(cache_path: str, timeout_s: int = 3600) -> bool:
        start_time = time.time()
        while time.time() - start_time < timeout_s:
            if os.path.exists(cache_path):
                return True
            time.sleep(1)
        return os.path.exists(cache_path)

    def _save_dataset_cache(cache_path: str, payload: Dict):
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        tmp_path = f"{cache_path}.tmp.{os.getpid()}"
        torch.save(payload, tmp_path)
        os.replace(tmp_path, cache_path)


    class SupervisedDataset(Dataset):
        QUESTION_PROMPT = "\nAnswer the above question. First think step by step and then answer the final number.\n"
        QUESTION_DA_PROMPT = "\nAnswer the above question. Answer the final number directly in one number.\n"
        def __init__(self, data_name, raw_data, tokenizer, bot, eot, split_name="train", data_path=None):
            super(SupervisedDataset, self).__init__()
            cache_path = _dataset_cache_file(split_name, data_path, tokenizer, bot)
            should_use_cache = cache_path is not None and not training_args.overwrite_dataset_cache
            is_rank_zero = int(os.environ.get("RANK", "0")) == 0

            if should_use_cache and os.path.exists(cache_path):
                logging.warning(f"Loading cached {split_name} dataset from {cache_path}")
                cached = torch.load(cache_path, map_location="cpu", weights_only=False)
                self.data_name = cached["data_name"]
                self.data_dict = cached["data_dict"]
                self.questions = cached["questions"]
                self.segments = cached["segments"]
                self.answers = cached["answers"]
                self.keys = list(self.data_dict.keys())
                self.length_grouping_lengths = _compute_length_grouping_lengths(
                    self.data_dict,
                    tokenizer.pad_token_id,
                )
                _log_length_grouping_summary(split_name, self.length_grouping_lengths)
                return

            if should_use_cache and not is_rank_zero:
                logging.warning(f"Waiting for cached {split_name} dataset at {cache_path}")
                if _wait_for_cache(cache_path):
                    cached = torch.load(cache_path, map_location="cpu", weights_only=False)
                    self.data_name = cached["data_name"]
                    self.data_dict = cached["data_dict"]
                    self.questions = cached["questions"]
                    self.segments = cached["segments"]
                    self.answers = cached["answers"]
                    self.keys = list(self.data_dict.keys())
                    self.length_grouping_lengths = _compute_length_grouping_lengths(
                        self.data_dict,
                        tokenizer.pad_token_id,
                    )
                    _log_length_grouping_summary(split_name, self.length_grouping_lengths)
                    return
                logging.warning(f"Timed out waiting for {split_name} dataset cache; rebuilding locally.")

            logging.warning("Formatting inputs...")

            self.data_name = data_name
            step_policy = StepSegmentPolicy(data_name)
            if training_args.segment_mode == "fixed_token":
                self.segment_policy = FixedTokenSegmentPolicy(
                    data_name=data_name,
                    tokenizer=tokenizer,
                    token_count=training_args.fixed_token_count,
                )
            else:
                self.segment_policy = step_policy
            questions, segment_inputs, segments, answers = [], [], [], []
            skipped_too_long_question = 0
            skipped_too_long_total_text = 0
            skipped_too_many_segments = 0
            is_openr1 = "openr1" in data_name

            for num_iter, example in tqdm(enumerate(raw_data)):
                if training_args.exp_mode and num_iter > training_args.exp_data_num:
                    break
                question = f"{example['question']}".strip()
                text_segments = step_policy.build_segments(example)
                if not text_segments:
                    continue

                if is_openr1:
                    question_token_num = len(
                        tokenizer(
                            question,
                            add_special_tokens=True,
                            truncation=False,
                            return_attention_mask=False,
                        ).input_ids
                    )
                    if question_token_num > _source_content_max_length(training_args):
                        skipped_too_long_question += 1
                        continue
                else:
                    full_text = question + " " + " ".join(text_segments)
                    token_num = len(tokenizer.encode(full_text))
                    if token_num > training_args.max_token_num:
                        skipped_too_long_total_text += 1
                        continue

                sample_segments = self.segment_policy.build_segments(example)
                if len(sample_segments) == 0:
                    continue
                if is_openr1 and len(sample_segments) > training_args.max_rollout_steps:
                    skipped_too_many_segments += 1
                    continue
                questions.append(question)
                segment_inputs.append(sample_segments)
                if training_args.segment_mode == "fixed_token":
                    segments.append([
                        tokenizer.decode(segment.tolist(), skip_special_tokens=True)
                        for segment in sample_segments
                    ])
                else:
                    segments.append(sample_segments)
                answers.append(text_segments[-1])
            if training_args.exp_mode:
                questions = questions[:training_args.exp_data_num]
                segment_inputs = segment_inputs[:training_args.exp_data_num]
                segments = segments[:training_args.exp_data_num]
                answers = answers[:training_args.exp_data_num]

            print(f"{len(segments)} data in total...")
            if is_openr1:
                logging.warning(
                    "OpenR1 dataset filter summary for %s: kept=%s "
                    "skipped_too_long_question=%s skipped_too_many_segments=%s",
                    split_name,
                    len(segments),
                    skipped_too_long_question,
                    skipped_too_many_segments,
                )
            elif skipped_too_long_total_text:
                logging.warning(
                    "Dataset filter summary for %s: kept=%s skipped_too_long_total_text=%s",
                    split_name,
                    len(segments),
                    skipped_too_long_total_text,
                )
            logging.warning("Tokenizing inputs... This may take some time...")

            self.data_dict = preprocess(questions, segment_inputs, tokenizer, bot)
            self.questions = questions
            self.segments = segments
            self.answers = answers
            self.keys = list(self.data_dict.keys())
            self.length_grouping_lengths = _compute_length_grouping_lengths(
                self.data_dict,
                tokenizer.pad_token_id,
            )
            _log_length_grouping_summary(split_name, self.length_grouping_lengths)

            if cache_path is not None and is_rank_zero:
                logging.warning(f"Saving cached {split_name} dataset to {cache_path}")
                _save_dataset_cache(
                    cache_path,
                    {
                        "data_name": self.data_name,
                        "data_dict": self.data_dict,
                        "questions": self.questions,
                        "segments": self.segments,
                        "answers": self.answers,
                        "length_group_key": training_args.plat_length_group_key,
                    },
                )


        def __len__(self):
            return len(self.data_dict["encoder_input_ids"])

        def __getitem__(self, i) -> Dict[str, torch.Tensor]:
            return {key: self.data_dict[key][i] for key in self.keys}

    @dataclass
    class DataCollatorForSupervisedDataset(object):
        tokenizer: transformers.PreTrainedTokenizer

        def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
            encoder_input_ids, segment_input_ids = tuple(
                [instance[key] for instance in instances]
                for key in ("encoder_input_ids", "segment_input_ids")
            )


            reversed_input_ids = [seq.flip(0) for seq in encoder_input_ids]
            encoder_input_ids = torch.nn.utils.rnn.pad_sequence(reversed_input_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id).flip(1)

            num_segments = torch.tensor([len(segments) for segments in segment_input_ids], dtype=torch.long)
            max_segments = int(num_segments.max().item())
            max_segment_len = max(
                len(segment)
                for segments in segment_input_ids
                for segment in segments
            )

            padded_segments = torch.full(
                (len(instances), max_segments, max_segment_len),
                self.tokenizer.pad_token_id,
                dtype=torch.long,
            )
            padded_segment_mask = torch.zeros(
                (len(instances), max_segments, max_segment_len),
                dtype=torch.long,
            )

            for batch_idx, segments in enumerate(segment_input_ids):
                for segment_idx, segment in enumerate(segments):
                    segment_len = len(segment)
                    padded_segments[batch_idx, segment_idx, :segment_len] = segment
                    padded_segment_mask[batch_idx, segment_idx, :segment_len] = (
                        segment != self.tokenizer.pad_token_id
                    ).long()

            return dict(
                encoder_input_ids=encoder_input_ids,
                encoder_attention_mask=encoder_input_ids.ne(self.tokenizer.pad_token_id),
                segment_input_ids=padded_segments,
                segment_attention_mask=padded_segment_mask,
                num_segments=num_segments,
            )

    def make_supervised_data_module(tokenizer, data_args) -> Dict:
        logging.warning("Downloading Data")
        if "icot" in data_args.data_name:
            dataset = read_json(training_args.icot_train_path)
            eval_dataset = read_json(training_args.icot_eval_path)
            if dataset is None:
                raise ValueError(f"Unable to load icot data from {training_args.icot_train_path}")
            if eval_dataset is None:
                raise ValueError(f"Unable to load icot data from {training_args.icot_eval_path}")
            train_dataset = SupervisedDataset(data_name=data_args.data_name, raw_data=dataset, tokenizer=tokenizer, bot=model.bot_id, eot=model.eot_id, split_name="train", data_path=training_args.icot_train_path)
            eval_dataset = SupervisedDataset(data_name=data_args.data_name, raw_data=eval_dataset, tokenizer=tokenizer, bot=model.bot_id, eot=model.eot_id, split_name="eval", data_path=training_args.icot_eval_path)
            data_collator = DataCollatorForSupervisedDataset(tokenizer=tokenizer)
            return dict(train_dataset=train_dataset, eval_dataset=eval_dataset, data_collator=data_collator)
        elif "openr1" in data_args.data_name:
            rows = read_json_or_jsonl(training_args.openr1_data_path)
            if training_args.openr1_use_full_train:
                dataset, skipped_train = adapt_all_openr1_rows(
                    rows,
                    unbox_final_cot_answer=training_args.openr1_unbox_final_cot_answer,
                )
            else:
                dataset, skipped_train = split_openr1_rows(
                    rows,
                    split_name="train",
                    eval_modulo=training_args.openr1_eval_modulo,
                    eval_bucket=training_args.openr1_eval_bucket,
                    unbox_final_cot_answer=training_args.openr1_unbox_final_cot_answer,
                )
            if training_args.external_eval_data_path:
                external_rows = read_json_or_jsonl(training_args.external_eval_data_path)
                eval_rows, skipped_eval = adapt_high_math_eval_rows(external_rows)
                eval_data_name = training_args.external_eval_data_name or "math500"
            else:
                eval_rows, skipped_eval = split_openr1_rows(
                    rows,
                    split_name="eval",
                    eval_modulo=training_args.openr1_eval_modulo,
                    eval_bucket=training_args.openr1_eval_bucket,
                    unbox_final_cot_answer=training_args.openr1_unbox_final_cot_answer,
                )
                eval_data_name = data_args.data_name
            logging.warning(
                "OpenR1 adapted rows: train=%s eval=%s skipped_train=%s skipped_eval=%s full_train=%s eval_data_name=%s",
                len(dataset),
                len(eval_rows),
                skipped_train,
                skipped_eval,
                training_args.openr1_use_full_train,
                eval_data_name,
            )
            train_dataset = SupervisedDataset(
                data_name=data_args.data_name,
                raw_data=dataset,
                tokenizer=tokenizer,
                bot=model.bot_id,
                eot=model.eot_id,
                split_name="train",
                data_path=training_args.openr1_data_path,
            )
            eval_dataset = SupervisedDataset(
                data_name=eval_data_name,
                raw_data=eval_rows,
                tokenizer=tokenizer,
                bot=model.bot_id,
                eot=model.eot_id,
                split_name="eval",
                data_path=training_args.external_eval_data_path or training_args.openr1_data_path,
            )
            data_collator = DataCollatorForSupervisedDataset(tokenizer=tokenizer)
            return dict(train_dataset=train_dataset, eval_dataset=eval_dataset, data_collator=data_collator)
        elif "strategy" in data_args.data_name:
            dataset = load_dataset("zen-E/StrategyQA_CoT_GPT4o")["train"]
            train_dataset = SupervisedDataset(data_name=data_args.data_name, raw_data=dataset, tokenizer=tokenizer, bot=model.bot_id, eot=model.eot_id, split_name="train", data_path=None)
            data_collator = DataCollatorForSupervisedDataset(tokenizer=tokenizer)
            return dict(train_dataset=train_dataset, eval_dataset=None, data_collator=data_collator)
        elif "commonsense" in data_args.data_name:
            dataset = load_dataset("zen-E/CommonsenseQA-GPT4omini")["train"]
            train_dataset = SupervisedDataset(data_name=data_args.data_name, raw_data=dataset, tokenizer=tokenizer, bot=model.bot_id, eot=model.eot_id, split_name="train", data_path=None)
            data_collator = DataCollatorForSupervisedDataset(tokenizer=tokenizer)
            return dict(train_dataset=train_dataset, eval_dataset=None, data_collator=data_collator)
        elif "prontoqa" in data_args.data_name:
            with open("data/prontoqa_train.json") as f:
                dataset = json.load(f)
            train_dataset = SupervisedDataset(data_name=data_args.data_name, raw_data=dataset, tokenizer=tokenizer, bot=model.bot_id, eot=model.eot_id, split_name="train", data_path="data/prontoqa_train.json")
            data_collator = DataCollatorForSupervisedDataset(tokenizer=tokenizer)
            return dict(train_dataset=train_dataset, eval_dataset=None, data_collator=data_collator)
        else:
            raise NotImplementedError(f"Dataset {data_args.data_name} is not supported.")

    training_args.output_dir = os.path.join(
        training_args.output_dir,
        training_args.expt_name,
        model_args.model_name_or_path.split('/')[-1],
        f"ep_{int(training_args.num_train_epochs)}",
        f"lr_{training_args.learning_rate}",
        f"seed_{training_args.seed}",
    )

    data_module = make_supervised_data_module(tokenizer=tokenizer, data_args=data_args)
    if int(os.environ.get("RANK", "0")) == 0:
        model.save_plat_config(training_args.output_dir)
    trainer = CustomTrainer(model=model, processing_class=tokenizer, args=training_args, **data_module)
    trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)


    trainer.save_state()
    trainer.save_model(output_dir=training_args.output_dir)


if __name__ == "__main__":
    train()
