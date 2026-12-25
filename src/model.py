import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig, GPTNeoXForCausalLM
import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import random
from dataclasses import dataclass, field
from typing import Optional
from peft import (
    get_peft_model,
    PeftModel,
    PeftConfig
)
from torch.nn.functional import gelu
import math
from safetensors.torch import load_file
from transformers.modeling_outputs import ModelOutput
import random
import copy
from torch.cuda.amp import autocast
from typing import List, Sequence, Iterable, Union, Optional
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class ModelArguments:
    model_name_or_path: str = field(default="mistralai/Mistral-7B-Instruct-v0.2")
    separate_decoder_name: str = field(default="")
    planner_init_path: Optional[str] = field(
        default=None,
        metadata={"help": "Optional full CoT-SFT checkpoint used to initialize the Planner."},
    )
    decoder_init_path: Optional[str] = field(
        default=None,
        metadata={"help": "Optional full CoT-SFT checkpoint used to initialize the independent decoder."},
    )
    lora_r: int = field(default=128, metadata={"help": "lora rank"})
    lora_dropout: float = field(default=0.05, metadata={"help": "lora dropout"})
    full_precision: bool = field(default=True, metadata={"help": "whether use int4 for the base model"})
    use_decoder: bool = field(default=True, metadata={"help": "Use a separate separate decoder by default."})
    decoder_path: str = field(default=None, metadata={"help": "Optional decoder checkpoint path. If unset, instantiate a second decoder from model_name_or_path."})
    soft_weight: float = field(default=None, metadata={"help": "soft weight"})
    save_ablation: bool = field(
        default=False,
        metadata={"help": "Save ablation results. Only True when specified in command line."},
    )
    train: bool = field(
        default=True,
        metadata={
            "help": "if true, the model ckpt will be initialized for training; else, it's for inference"
        },
    )
    lora_init: bool = field(
        default=False,
        metadata={"help": "True: Use zero and gaussian initialization; False: Load adapters from LoftQ in HF hub."},
    )
    token: Optional[str] = field(
        default=None,
        metadata={"help": "HF token to access to private models, e.g., meta-llama"},
    )
    adapter_name_or_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to the LoRA adapter. Used in evaluation or resuming from the checkpoint."},
    )
    lora_alpha: int = field(
        default=16,
        metadata={"help": "LoftQ does not require this config. Used for QLoRA."},
    )
    ckpt_dir: Optional[str] = field(default=None, metadata={"help": "checkpoint dir for inference."})

@dataclass
class DataArguments:
    data_name: str = field(
        default=None, metadata={"help": "Path to the training data."}
    )
    debug_data: bool = field(
        default=False,
        metadata={
            "help": "Enable debug dataset to quickly verify the training process"
        },
    )
    batch_size: int = field(default=1, metadata={"help": "batch size during inference"})

@dataclass
class TrainingArguments(transformers.TrainingArguments):
    cache_dir: Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")
    model_max_length: int = field(
        default=28000,
        metadata={
            "help": "Maximum sequence length. Sequences will be right padded (and possibly truncated)."
        },
    )
    restore_from: str = field(
        default="",
        metadata={
            "help": "The checkpoint that should be restored from for fine-tuning"
        },
    )
    per_device_train_batch_size: int = field(
        default=1,
    )
    per_device_eval_batch_size: int = field(
        default=1,
    )
    expt_name: str = field(
        default="default",
        metadata={"help": "Experiment name"},
    )
    icot_train_path: str = field(default="data/gsm_train.json", metadata={"help":"Default JSON training data path for icot-style runs."})
    icot_eval_path: str = field(default="data/gsm_valid.json", metadata={"help":"Default JSON evaluation data path for icot-style runs."})
    num_latent_for_a_step: int = field(default=1, metadata={"help": "Number of latent tokens used as the prefix for each step."})
    segment_mode: str = field(
        default="step",
        metadata={"help": "Supervision segmentation: step or fixed_token."},
    )
    fixed_token_count: int = field(
        default=2,
        metadata={"help": "Number of decoded content tokens per latent state in fixed_token mode."},
    )
    state_aggregation_mode: str = field(
        default="none",
        metadata={"help": "Decoder-state aggregation: none or ema."},
    )
    ema_alpha: float = field(
        default=0.5,
        metadata={"help": "Weight of the current raw latent in slot-wise EMA aggregation."},
    )
    latent_history_noise_std: float = field(
        default=0.0,
        metadata={"help": "Training-only Gaussian noise added when non-initial raw latents re-enter the Planner."},
    )
    use_lora: bool = field(default=True, metadata={"help": "Use lora or not."})
    greedy: bool = field(default=False, metadata={"help": "Greedy decoding during inference."})
    exp_mode: bool = field(default=False, metadata={"help": "Use partial number of data. for debugging."})
    exp_data_num: int = field(default=10000, metadata={"help": "The number of data used in exp mode"})
    use_prj: bool = field(default=False, metadata={"help": "Use the latent projection module for latent generation."})
    prj_dim: int = field(default=2048, metadata={"help": "Hidden dim of the latent projection module."})
    prj_dropout: float = field(default=0.0, metadata={"help": "Dropout ratio for the latent projection module."})
    prj_no_ln: bool = field(default=False, metadata={"help": "Remove the LayerNorm from the latent projection module."})
    distill_loss_div_std: bool = field(default=False, metadata={"help": "Divide the distillation loss by a std for normallisation."})
    distill_loss_type: str = field(default="smooth_l1", metadata={"help": "Specify the distillation loss. Use smoothL1 by default."})
    distill_loss_factor: float = field(default=1.0, metadata={"help": "A multiplier of the distillation loss."})
    explain_loss_factor: float = field(default=1.0, metadata={"help": "A multiplier of the explain loss."})
    ref_loss_factor: float = field(default=1.0, metadata={"help": "A multiplier of the distillation loss."})
    inf_latent_iterations: int = field(default=1, metadata={"help": ""})
    max_rollout_steps: int = field(default=20, metadata={"help": "Safety cap for rollout-until-answer inference."})
    inf_num_iterations: int = field(default=5, metadata={"help": "Run multiple times during inference"})
    remove_eos: bool = field(default=False, metadata={"help": "Do not add <eos> as a delimiter to split QA."})
    print_ref_model_stats: bool = field(default=False, metadata={"help": "Print some stats for the teacher task."})
    include_last_cot: bool = field(default=False, metadata={"help": "Include the last CoT step in the training data."})
    fix_attn_mask: bool = field(default=False, metadata={"help": "Correct a bug about attention mask."})
    log_full: bool = field(default=False, metadata={"help": "Log all losses."})
    print_loss: bool = field(default=True)
    max_token_num: int = field(default=1000, metadata={"help": "Limit the longest data to avoid OOM."})
    question_max_length: int = field(default=256, metadata={"help": "Maximum tokenized question length before appending the latent BOS token."})
    gen_eval_max_new_tokens: int = field(default=256, metadata={"help": "Max new tokens for generation eval."})
    gen_eval_num_samples: int = field(default=200, metadata={"help": "Max eval samples used for generation eval."})
    dataset_cache_dir: Optional[str] = field(default=None, metadata={"help": "Directory for cached formatted/tokenized datasets."})
    overwrite_dataset_cache: bool = field(default=False, metadata={"help": "Rebuild cached formatted/tokenized datasets."})
    openr1_data_path: str = field(default="data/openr1_math_train.jsonl", metadata={"help": "Raw OpenR1-Math jsonl path."})
    openr1_eval_modulo: int = field(default=20, metadata={"help": "Use one deterministic problem hash bucket out of this modulo for validation."})
    openr1_eval_bucket: int = field(default=0, metadata={"help": "Validation bucket id for OpenR1 problem-level split."})
    openr1_unbox_final_cot_answer: bool = field(default=True, metadata={"help": "Replace the final \\boxed{...} in cot_answer with its content before fixed-token chunking."})
    openr1_use_full_train: bool = field(default=False, metadata={"help": "Use all adapted OpenR1 rows for training instead of holding out a hash eval bucket."})
    external_eval_data_path: str = field(default="", metadata={"help": "Optional external json/jsonl eval data path, e.g. Math-500 for OpenR1 high-math training."})
    external_eval_data_name: str = field(default="", metadata={"help": "Dataset name for external eval data, e.g. math500."})
    train_debug_log: bool = field(default=False, metadata={"help": "Write train_debug_log.jsonl during training."})
    train_text_log: bool = field(default=False, metadata={"help": "Write train_text_log.txt during training."})
    train_text_log_interval: int = field(default=50, metadata={"help": "Step interval for train_text_log.txt."})
    train_text_log_filename: str = field(default="train_text_log.txt", metadata={"help": "Filename for train text log."})
    decoder_context_mode: str = field(
        default="current",
        metadata={
            "help": "Decoder readout context: current, latent_history, or question_latent_history."
        },
    )
    plat_length_group_key: str = field(
        default="num_segments",
        metadata={
            "help": "Length proxy used when group_by_length is enabled: num_segments, decoder_tokens, token_cost, or encoder_plus_segments."
        },
    )
    use_token_budget_batching: bool = field(
        default=False,
        metadata={"help": "Use variable-size micro-batches capped by padded latent-step cost."},
    )
    max_padded_segments_per_micro_batch: int = field(
        default=0,
        metadata={
            "help": "Maximum batch_size * max(num_segments) per dynamic micro-batch. Values <=0 disable the budget cap."
        },
    )
    token_budget_max_micro_batch_size: int = field(
        default=0,
        metadata={"help": "Optional maximum number of samples in a dynamic micro-batch. Values <=0 mean no explicit cap."},
    )
    token_budget_grouping_window_size: int = field(
        default=0,
        metadata={"help": "Shuffle window size before length sorting for token-budget batching. Values <=0 use an automatic window."},
    )

def print_trainable_parameters(model):
    trainable_parameters = 0
    all_param = 0
    for _, param in model.named_parameters():
        all_param += param.numel()
        if param.requires_grad:
            trainable_parameters += param.numel()
    print(
        f"trainable params: {trainable_parameters} || all params: {all_param} || trainable%: {100 * trainable_parameters / all_param}"
    )
    for name, param in model.named_parameters():
        if param.requires_grad:
            print(name, param.shape)


def freeze_model(model):
    for _, param in model.named_parameters():
        param.requires_grad = False

def get_steps(
    ref_input_ids: Union[torch.Tensor, Sequence[Sequence[int]]],
    latent_num: int = 2,
    start_ids: Iterable[int] = (2501, 1134),
    end_id: int = 2511,
    eot_id: int = 128009,
    pad_id: int = 128256,
    stop_ids: Iterable[int] = (128009, 128256),
    trim_at_first_stop: bool = True,
) -> List[List[List[int]]]:
    if isinstance(ref_input_ids, torch.Tensor):
        assert ref_input_ids.dim() == 2, "ref_input_ids must be a 2D [B, T] tensor"
        batch = ref_input_ids
        B, T = batch.size()
        as_lists = batch.detach().cpu().tolist()
    else:
        as_lists = ref_input_ids
        B = len(as_lists)

    start_set = set(start_ids)
    stop_set = set(stop_ids)

    result: List[List[List[int]]] = []
    for b in range(B):
        seq: List[int] = list(as_lists[b])
        if trim_at_first_stop:
            for k, tok in enumerate(seq):
                if tok in stop_set:
                    seq = seq[:k]
                    break

        steps_for_sample: List[List[int]] = []
        i = 0
        n = len(seq)
        while i < n:
            tok = seq[i]
            if tok in start_set:
                j = i + 1
                end_pos: Optional[int] = None
                while j < n:
                    if seq[j] == end_id:
                        end_pos = j
                        break
                    if seq[j] in stop_set:
                        break
                    j += 1
                if end_pos is not None:
                    steps_for_sample.append(seq[i:end_pos + 1] + [eot_id])
                    i = end_pos + 1
                    continue
            i += 1

        max_steps = latent_num
        if len(steps_for_sample) > max_steps:
            kept = steps_for_sample[:max_steps - 1]
            merged: List[int] = []
            for s in steps_for_sample[max_steps - 1:]:
                if len(s) > 0 and s[-1] == eot_id:
                    merged.extend(s[:-1])
                else:
                    merged.extend(s)
            merged.append(eot_id)
            kept.append(merged)
            steps_for_sample = kept

        elif len(steps_for_sample) < max_steps:
            while len(steps_for_sample) < max_steps:
                steps_for_sample.append([pad_id])
        else:

            ...

        result.append(steps_for_sample)

    return result

def pad_steps(
    step_list,
    pad_id: int = 128256
):
    max_len = max(len(step) for steps in step_list for step in steps)

    S_max = max(len(steps) for steps in step_list)

    L_max = max(len(step) for steps in step_list for step in steps)

    result: List[List[List[int]]] = []
    for steps in step_list:
        padded_steps: List[List[int]] = []
        for step in steps:
            cur = list(step)
            pad_len = L_max - len(cur)
            if pad_len > 0:
                cur = cur + [pad_id] * pad_len
            padded_steps.append(cur)
        while len(padded_steps) < S_max:
            padded_steps.append([pad_id] * L_max)
        result.append(padded_steps)

    return result

def dedup_trailing_pads(explain_embds_list, pad_id=128256):
    if not explain_embds_list:
        return []

    max_len = len(explain_embds_list[0])

    while max_len > 1:
        if all(row[max_len - 2] == pad_id for row in explain_embds_list):
            max_len -= 1
        else:
            break

    return [row[:max_len] for row in explain_embds_list]

class LowRankProjector(nn.Module):
    def __init__(self, input_dim, output_dim, rank=64):
        super(LowRankProjector, self).__init__()
        self.rank = rank
        self.U = nn.Parameter(torch.randn(input_dim, rank))
        self.V = nn.Parameter(torch.randn(rank, output_dim))

    def forward(self, x):
        return torch.matmul(torch.matmul(x, self.U), self.V)

class PLaTModel(torch.nn.Module):
    def __init__(self, model_args, training_args, lora_config):
        super().__init__()
        self.model_args = model_args
        self.training_args = training_args
        self.model_name = model_args.model_name_or_path
        self.planner_init_path = model_args.planner_init_path or self.model_name
        self.decoder_init_path = (
            model_args.decoder_init_path
            or model_args.separate_decoder_name
            or model_args.planner_init_path
            or self.model_name
        )

        model_wrapper_class = AutoModelForCausalLM
        if model_args.full_precision:
            self.planner = model_wrapper_class.from_pretrained(
                    self.planner_init_path,
                    torch_dtype=(
                        torch.float16 if training_args.bf16 is False else torch.bfloat16
                    ),

                    resume_download=True,
                )
        else:
            self.planner = model_wrapper_class.from_pretrained(
                    self.planner_init_path,
                    torch_dtype=(
                        torch.float16 if training_args.bf16 is False else torch.bfloat16
                    ),

                    resume_download=True,
                    quantization_config=transformers.BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_compute_dtype=torch.bfloat16,
                        bnb_4bit_use_double_quant=False,
                        bnb_4bit_quant_type='nf4',
                    )
                )

        self.decoder = None
        self.pj_in = nn.Identity()
        self.pj_out = nn.Identity()
        if model_args.use_decoder:
            if model_args.decoder_path:
                self.decoder = model_wrapper_class.from_pretrained(
                    model_args.decoder_path,
                    torch_dtype=(
                        torch.float16 if training_args.bf16 is False else torch.bfloat16
                    ),

                    resume_download=True,
                )
                if self.planner.lm_head.in_features == self.decoder.lm_head.in_features:
                    self.pj_in = nn.Identity()
                else:
                    self.pj_in = nn.Linear(self.planner.lm_head.in_features, self.decoder.lm_head.in_features)

                input_dim = self.decoder.lm_head.out_features
                output_dim = self.planner.lm_head.out_features
                if input_dim == output_dim:
                    self.pj_out = nn.Identity()
                else:
                    self.pj_out = LowRankProjector(input_dim, output_dim, rank=input_dim // 4)
            else:
                self.decoder = model_wrapper_class.from_pretrained(
                        self.decoder_init_path,
                        torch_dtype=(
                            torch.float16 if training_args.bf16 is False else torch.bfloat16
                        ),

                        resume_download=True,
                    )


        ori_vocab_size = self.planner.config.vocab_size
        self.training = self.model_args.train


        self.pad_token_id = ori_vocab_size
        self.bot_id = ori_vocab_size + 1
        self.eot_id = ori_vocab_size + 2

        self.planner.resize_token_embeddings(
            ori_vocab_size + 3
        )

        self.dim = self.planner.config.hidden_size
        self.num_latent_for_a_step = max(1, int(training_args.num_latent_for_a_step))
        self.segment_mode = str(training_args.segment_mode).lower()
        if self.segment_mode not in {"step", "fixed_token"}:
            raise ValueError(
                f"segment_mode must be 'step' or 'fixed_token', got {training_args.segment_mode!r}."
            )
        self.fixed_token_count = int(training_args.fixed_token_count)
        if self.fixed_token_count <= 0:
            raise ValueError(
                f"fixed_token_count must be positive, got {self.fixed_token_count}."
            )
        self.state_aggregation_mode = str(training_args.state_aggregation_mode).lower()
        if self.state_aggregation_mode not in {"none", "ema"}:
            raise ValueError(
                f"state_aggregation_mode must be 'none' or 'ema', got {training_args.state_aggregation_mode!r}."
            )
        self.ema_alpha = float(training_args.ema_alpha)
        if not 0.0 <= self.ema_alpha <= 1.0:
            raise ValueError(f"ema_alpha must be in [0, 1], got {self.ema_alpha}.")
        self.latent_history_noise_std = float(training_args.latent_history_noise_std)
        if self.latent_history_noise_std < 0.0:
            raise ValueError(
                f"latent_history_noise_std must be non-negative, got {self.latent_history_noise_std}."
            )
        self.decoder_context_mode = str(training_args.decoder_context_mode).lower()
        valid_decoder_context_modes = {
            "current",
            "latent_history",
            "question_latent_history",
        }
        if self.decoder_context_mode not in valid_decoder_context_modes:
            raise ValueError(
                "decoder_context_mode must be one of "
                f"{sorted(valid_decoder_context_modes)}, got {training_args.decoder_context_mode!r}."
            )
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, use_fast=False)


        if training_args.use_lora:
            self.planner = get_peft_model(self.planner, lora_config)
        if self.decoder is None:


            self.decoder = self.planner


        self.use_prj = training_args.use_prj
        self.prj_no_ln = training_args.prj_no_ln
        if training_args.use_prj:
            self.prj = nn.Sequential(
                nn.Dropout(training_args.prj_dropout),
                nn.Linear(self.dim, training_args.prj_dim),
                nn.GELU(),
                nn.Linear(training_args.prj_dim, self.dim),
            )
            if not self.prj_no_ln:
                self.prj.add_module("ln", nn.LayerNorm(self.dim))


        self.print_loss = training_args.print_loss
        self.ref_loss_factor = training_args.ref_loss_factor


        self.loss_fct = nn.CrossEntropyLoss(ignore_index=-100)


        self.distill_loss_div_std = training_args.distill_loss_div_std
        self.distill_loss_type = training_args.distill_loss_type
        self.distill_loss_factor = training_args.distill_loss_factor
        if self.distill_loss_type == "smooth_l1":
            self.distill_loss_fct = nn.SmoothL1Loss()
        elif self.distill_loss_type == "l2":
            self.distill_loss_fct = nn.MSELoss()
        else:
            raise NotImplementedError


        self.explain_loss_factor = training_args.explain_loss_factor

        self.fix_attn_mask = training_args.fix_attn_mask

        if self.tokenizer.pad_token_id is None:
            self.tokenizer.add_special_tokens({'pad_token': '[PAD]'})
            self.tokenizer.pad_token_id = self.pad_token_id

        if self.training:
            self.init()

    def get_embd(self, model, model_name):
        try:
            if "pythia" in model_name.lower():
                return model.get_base_model().gpt_neox.embed_in
            elif "gpt2" in model_name.lower():
                try:
                    return model.get_base_model().transformer.wte
                except Exception:
                    return model.transformer.wte
            else:
                try:
                    return model.get_base_model().model.embed_tokens
                except Exception:
                    return model.model.embed_tokens
        except AttributeError:
            if "pythia" in model_name:
                return model.gpt_neox.embed_in
            raise NotImplementedError

    def init(self):
        print_trainable_parameters(self)
        if (
            self.training_args.restore_from is not None
            and self.training_args.restore_from != ""
        ):
            print(
                f"Loading from the pretrained checkpoint: {self.training_args.restore_from}..."
            )
            state_dict = load_file(self.training_args.restore_from)
            self.load_state_dict(state_dict)
            print(f"Finished loading from {self.training_args.restore_from}")

    def get_plat_config(self):
        return {
            "format_version": 2,
            "model": {
                "model_name_or_path": self.model_args.model_name_or_path,
                "planner_init_path": self.model_args.planner_init_path,
                "decoder_init_path": self.model_args.decoder_init_path,
                "separate_decoder_name": self.model_args.separate_decoder_name,
                "use_decoder": self.model_args.use_decoder,
                "decoder_path": self.model_args.decoder_path,
                "full_precision": self.model_args.full_precision,
                "lora_r": self.model_args.lora_r,
                "lora_alpha": self.model_args.lora_alpha,
                "lora_dropout": self.model_args.lora_dropout,
                "lora_init": self.model_args.lora_init,
            },
            "training": {
                "use_lora": self.training_args.use_lora,
                "use_prj": self.training_args.use_prj,
                "prj_dim": self.training_args.prj_dim,
                "prj_dropout": self.training_args.prj_dropout,
                "prj_no_ln": self.training_args.prj_no_ln,
                "num_latent_for_a_step": self.num_latent_for_a_step,
                "segment_mode": self.segment_mode,
                "fixed_token_count": self.fixed_token_count,
                "state_aggregation_mode": self.state_aggregation_mode,
                "ema_alpha": self.ema_alpha,
                "latent_history_noise_std": self.latent_history_noise_std,
                "decoder_context_mode": self.decoder_context_mode,
                "remove_eos": self.training_args.remove_eos,
                "max_rollout_steps": self.training_args.max_rollout_steps,
                "gen_eval_max_new_tokens": self.training_args.gen_eval_max_new_tokens,
                "bf16": self.training_args.bf16,
            },
        }

    def save_plat_config(self, output_dir: str):
        os.makedirs(output_dir, exist_ok=True)
        config_path = os.path.join(output_dir, "plat_config.json")
        with open(config_path, "w", encoding="utf-8") as config_file:
            json.dump(self.get_plat_config(), config_file, ensure_ascii=False, indent=2)

    def _apply_latent_projection(self, latent_embd: torch.Tensor) -> torch.Tensor:
        if not self.use_prj:
            return latent_embd
        with autocast(dtype=torch.bfloat16, enabled=True):
            return self.prj(latent_embd)

    def _planner_input(self, latent_embd: torch.Tensor, latent_index: int) -> torch.Tensor:
        if (
            self.training
            and self.latent_history_noise_std > 0.0
            and latent_index > 0
        ):
            return latent_embd + torch.randn_like(latent_embd) * self.latent_history_noise_std
        return latent_embd

    def _planner_step(
        self,
        latent_embd: torch.Tensor,
        past_key_values,
        latent_index: int,
        planner_attention_mask: Optional[torch.LongTensor],
    ):
        model_dtype = next(self.planner.parameters()).dtype
        planner_input = self._planner_input(latent_embd.to(model_dtype), latent_index)
        planner_attention_mask = self._extend_attention_mask(planner_attention_mask)
        with autocast(dtype=torch.bfloat16):
            outputs = self.planner(
                inputs_embeds=planner_input,
                use_cache=True,
                output_hidden_states=True,
                past_key_values=past_key_values,
                attention_mask=planner_attention_mask,
            )
        next_latent = outputs.hidden_states[-1][:, -1, :].unsqueeze(1).to(model_dtype)
        next_latent = self._apply_latent_projection(next_latent).to(model_dtype)
        return next_latent, outputs.past_key_values, planner_attention_mask

    @staticmethod
    def _extend_attention_mask(
        attention_mask: Optional[torch.LongTensor],
        num_tokens: int = 1,
    ) -> Optional[torch.LongTensor]:
        if attention_mask is None:
            return None
        extension = torch.ones(
            (attention_mask.size(0), num_tokens),
            dtype=attention_mask.dtype,
            device=attention_mask.device,
        )
        return torch.cat((attention_mask, extension), dim=-1)

    def _aggregate_decoder_state(
        self,
        raw_latent_chunk: torch.Tensor,
        previous_state: Optional[torch.Tensor],
        active_mask: Optional[torch.BoolTensor] = None,
    ):
        if self.state_aggregation_mode == "none" or previous_state is None:
            candidate = raw_latent_chunk
        else:
            candidate = self.ema_alpha * raw_latent_chunk + (1.0 - self.ema_alpha) * previous_state

        if previous_state is not None and active_mask is not None:
            update_mask = active_mask.view(-1, 1, 1)
            candidate = torch.where(update_mask, candidate, previous_state)
        return candidate

    def _append_decoder_state_history(
        self,
        decoder_state_history: Optional[torch.Tensor],
        current_state: torch.Tensor,
    ) -> torch.Tensor:
        if decoder_state_history is None:
            return current_state
        return torch.cat([decoder_state_history, current_state], dim=1)

    def _build_decoder_context_prefix(
        self,
        current_state: torch.Tensor,
        decoder_state_history: Optional[torch.Tensor] = None,
        encoder_input_ids: Optional[torch.LongTensor] = None,
        encoder_attention_mask: Optional[torch.LongTensor] = None,
        active_mask: Optional[torch.BoolTensor] = None,
    ):
        if self.decoder_context_mode == "current":
            prefix_embeds = current_state
            prefix_attention_mask = None
        else:
            if decoder_state_history is None:
                decoder_state_history = current_state
            prefix_embeds = decoder_state_history
            prefix_attention_mask = torch.ones(
                (prefix_embeds.size(0), prefix_embeds.size(1)),
                dtype=encoder_attention_mask.dtype if encoder_attention_mask is not None else torch.long,
                device=prefix_embeds.device,
            )

            if self.decoder_context_mode == "question_latent_history":
                if encoder_input_ids is None:
                    raise ValueError(
                        "encoder_input_ids is required when decoder_context_mode="
                        "'question_latent_history'."
                    )
                question_embeds = self.get_embd(self.planner, self.model_name)(encoder_input_ids)
                question_embeds = question_embeds.to(prefix_embeds.dtype)
                if encoder_attention_mask is None:
                    question_attention_mask = encoder_input_ids.ne(self.tokenizer.pad_token_id).long()
                else:
                    question_attention_mask = encoder_attention_mask.to(
                        device=prefix_embeds.device,
                        dtype=prefix_attention_mask.dtype,
                    )
                prefix_embeds = torch.cat([question_embeds, prefix_embeds], dim=1)
                prefix_attention_mask = torch.cat(
                    [question_attention_mask, prefix_attention_mask],
                    dim=1,
                )

        if active_mask is not None:
            prefix_embeds = prefix_embeds[active_mask]
            if prefix_attention_mask is not None:
                prefix_attention_mask = prefix_attention_mask[active_mask]
        return prefix_embeds, prefix_attention_mask

    def _sample_next_token(
        self,
        logits: torch.Tensor,
        do_sample: bool,
        temperature: float,
        top_k: int,
        top_p: float,
        generator: Optional[torch.Generator] = None,
    ) -> torch.LongTensor:
        if self.training_args.greedy or not do_sample:
            return torch.argmax(logits, dim=-1)

        logits = logits / temperature

        if top_k > 1:
            top_k_values, _ = torch.topk(logits, top_k, dim=-1)
            min_top_k_value = top_k_values[:, -1].unsqueeze(-1)
            logits[logits < min_top_k_value] = -float("inf")

        if top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
            cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            sorted_indices_to_remove = cumulative_probs > top_p
            if sorted_indices_to_remove.any():
                sorted_indices_to_remove = sorted_indices_to_remove.roll(1, dims=-1)
                sorted_indices_to_remove[:, 0] = False

            for batch_idx in range(logits.size(0)):
                logits[batch_idx, sorted_indices[batch_idx, sorted_indices_to_remove[batch_idx]]] = -float("inf")

        probs = F.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)

    @torch.no_grad()
    def _decode_from_state(
        self,
        state_latent_embd: torch.Tensor,
        state_attention_mask: Optional[torch.LongTensor] = None,
        max_new_tokens: int = 256,
        temperature: float = 0.1,
        top_k: int = 40,
        top_p: float = 0.95,
        do_sample: bool = True,
        generator: Optional[torch.Generator] = None,
    ):
        batch_size = state_latent_embd.size(0)
        model_dtype = next(self.decoder.parameters()).dtype

        decoder_latent_embd = state_latent_embd
        if self.model_args.decoder_path:
            decoder_latent_embd = self.pj_in(decoder_latent_embd)
        decoder_latent_embd = decoder_latent_embd.to(model_dtype)

        output = decoder_latent_embd
        finished = torch.zeros(batch_size, dtype=torch.bool, device=state_latent_embd.device)
        pred_tokens = [[] for _ in range(batch_size)]
        position_top5 = [[] for _ in range(batch_size)]
        decoder_past_key_values = None
        decoder_attention_mask = state_attention_mask

        for _ in range(max_new_tokens):
            out = self.decoder(
                inputs_embeds=output,
                output_hidden_states=False,
                attention_mask=decoder_attention_mask,
                use_cache=True,
                output_attentions=False,
                past_key_values=decoder_past_key_values,
            )
            decoder_past_key_values = out.past_key_values
            logits = out.logits[:, -1, :]
            if self.model_args.decoder_path:
                logits = self.pj_out(logits)
            logits = logits[:, :self.planner.config.vocab_size - 1]
            top5_indices = torch.topk(logits, k=5, dim=-1).indices

            next_token_ids = self._sample_next_token(
                logits=logits,
                do_sample=do_sample,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                generator=generator,
            )

            for batch_idx in range(batch_size):
                if finished[batch_idx]:
                    continue
                position_top5[batch_idx].append(
                    [self.tokenizer.decode(tok) for tok in top5_indices[batch_idx]]
                )
                pred_tokens[batch_idx].append(next_token_ids[batch_idx].item())
                if next_token_ids[batch_idx] == self.tokenizer.eos_token_id:
                    finished[batch_idx] = True

            if finished.all():
                break

            output = self.get_embd(self.planner, self.model_name)(next_token_ids).unsqueeze(1).to(model_dtype)
            if self.model_args.decoder_path:
                output = self.pj_in(output)
            output = output.to(model_dtype)
            if decoder_attention_mask is not None:
                decoder_attention_mask = self._extend_attention_mask(decoder_attention_mask)

        pred_text = [self.tokenizer.decode(tokens, skip_special_tokens=True) for tokens in pred_tokens]
        return pred_tokens, pred_text, position_top5

    @torch.no_grad()
    def _decode_from_state_lazy(
        self,
        state_latent_embd: torch.Tensor,
        answer_prefix: str,
        state_attention_mask: Optional[torch.LongTensor] = None,
        max_new_tokens: int = 256,
        temperature: float = 0.1,
        top_k: int = 40,
        top_p: float = 0.95,
        do_sample: bool = True,
        generator: Optional[torch.Generator] = None,
    ):
        batch_size = state_latent_embd.size(0)
        model_dtype = next(self.decoder.parameters()).dtype
        decoder_latent_embd = state_latent_embd
        if self.model_args.decoder_path:
            decoder_latent_embd = self.pj_in(decoder_latent_embd)
        output = decoder_latent_embd.to(model_dtype)

        finished = torch.zeros(batch_size, dtype=torch.bool, device=state_latent_embd.device)
        rejected = torch.zeros_like(finished)
        answer_matched = torch.zeros_like(finished)
        pred_tokens = [[] for _ in range(batch_size)]
        position_top5 = [[] for _ in range(batch_size)]
        decoder_past_key_values = None
        decoder_attention_mask = state_attention_mask
        normalized_prefix = answer_prefix.strip().lower()

        for _ in range(max_new_tokens):
            out = self.decoder(
                inputs_embeds=output,
                output_hidden_states=False,
                attention_mask=decoder_attention_mask,
                use_cache=True,
                output_attentions=False,
                past_key_values=decoder_past_key_values,
            )
            decoder_past_key_values = out.past_key_values
            logits = out.logits[:, -1, :]
            if self.model_args.decoder_path:
                logits = self.pj_out(logits)
            logits = logits[:, :self.planner.config.vocab_size - 1]
            top5_indices = torch.topk(logits, k=5, dim=-1).indices
            next_token_ids = self._sample_next_token(
                logits=logits,
                do_sample=do_sample,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                generator=generator,
            )

            for batch_idx in range(batch_size):
                if finished[batch_idx] or rejected[batch_idx]:
                    continue
                position_top5[batch_idx].append(
                    [self.tokenizer.decode(tok) for tok in top5_indices[batch_idx]]
                )
                pred_tokens[batch_idx].append(next_token_ids[batch_idx].item())
                if next_token_ids[batch_idx] == self.tokenizer.eos_token_id:
                    finished[batch_idx] = True
                    continue
                decoded = self.tokenizer.decode(
                    pred_tokens[batch_idx], skip_special_tokens=True
                ).lstrip().lower()
                if decoded.startswith(normalized_prefix):
                    answer_matched[batch_idx] = True
                elif not normalized_prefix.startswith(decoded):
                    rejected[batch_idx] = True

            if torch.all(finished | rejected):
                break
            output = self.get_embd(self.planner, self.model_name)(next_token_ids).unsqueeze(1).to(model_dtype)
            if self.model_args.decoder_path:
                output = self.pj_in(output)
            if decoder_attention_mask is not None:
                decoder_attention_mask = self._extend_attention_mask(decoder_attention_mask)

        pred_text = [self.tokenizer.decode(tokens, skip_special_tokens=True) for tokens in pred_tokens]
        return pred_tokens, pred_text, position_top5, answer_matched.tolist()

    @torch.no_grad()
    def _decode_from_state_fixed_lazy(
        self,
        state_latent_embd: torch.Tensor,
        answer_prefix: str,
        answer_started: Sequence[bool],
        already_finished: Sequence[bool],
        state_attention_mask: Optional[torch.LongTensor] = None,
        temperature: float = 0.1,
        top_k: int = 40,
        top_p: float = 0.95,
        do_sample: bool = True,
        generator: Optional[torch.Generator] = None,
    ):
        batch_size = state_latent_embd.size(0)
        model_dtype = next(self.decoder.parameters()).dtype
        output = state_latent_embd
        if self.model_args.decoder_path:
            output = self.pj_in(output)
        output = output.to(model_dtype)

        finished = list(already_finished)
        rejected = [False] * batch_size
        matched = list(answer_started)
        pred_tokens = [[] for _ in range(batch_size)]
        position_top5 = [[] for _ in range(batch_size)]
        decoder_past_key_values = None
        decoder_attention_mask = state_attention_mask
        normalized_prefix = answer_prefix.strip().lower()

        for _ in range(self.fixed_token_count):
            out = self.decoder(
                inputs_embeds=output,
                output_hidden_states=False,
                attention_mask=decoder_attention_mask,
                use_cache=True,
                output_attentions=False,
                past_key_values=decoder_past_key_values,
            )
            decoder_past_key_values = out.past_key_values
            logits = out.logits[:, -1, :]
            if self.model_args.decoder_path:
                logits = self.pj_out(logits)
            logits = logits[:, :self.planner.config.vocab_size - 1]
            top5_indices = torch.topk(logits, k=5, dim=-1).indices
            next_token_ids = self._sample_next_token(
                logits=logits,
                do_sample=do_sample,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                generator=generator,
            )
            sampled_ids = next_token_ids.tolist()
            top_rows = top5_indices.tolist()
            for batch_idx in range(batch_size):
                if finished[batch_idx] or rejected[batch_idx]:
                    continue
                position_top5[batch_idx].append(
                    [self.tokenizer.decode(tok) for tok in top_rows[batch_idx]]
                )
                pred_tokens[batch_idx].append(sampled_ids[batch_idx])
                if sampled_ids[batch_idx] == self.tokenizer.eos_token_id:
                    finished[batch_idx] = True
                    continue
                if not matched[batch_idx]:
                    decoded = self.tokenizer.decode(
                        pred_tokens[batch_idx], skip_special_tokens=True
                    ).lstrip().lower()
                    if decoded.startswith(normalized_prefix):
                        matched[batch_idx] = True
                    elif not normalized_prefix.startswith(decoded):
                        rejected[batch_idx] = True
            if all(done or reject for done, reject in zip(finished, rejected)):
                break
            output = self.get_embd(self.planner, self.model_name)(next_token_ids).unsqueeze(1).to(model_dtype)
            if self.model_args.decoder_path:
                output = self.pj_in(output)
            output = output.to(model_dtype)
            if decoder_attention_mask is not None:
                decoder_attention_mask = self._extend_attention_mask(decoder_attention_mask)

        pred_text = [self.tokenizer.decode(tokens, skip_special_tokens=True) for tokens in pred_tokens]
        outcomes = [
            "answer_continuation" if answer_started[row]
            else "matched_prefix" if matched[row]
            else "rejected_prefix_only"
            for row in range(batch_size)
        ]
        return pred_tokens, pred_text, position_top5, outcomes

    @torch.no_grad()
    def debug_teacher_forced_segments(
        self,
        encoder_input_ids: torch.LongTensor,
        segment_input_ids: torch.LongTensor,
        encoder_attention_mask: Optional[torch.LongTensor] = None,
        segment_attention_mask: Optional[torch.LongTensor] = None,
        num_segments: Optional[torch.LongTensor] = None,
    ):
        was_training = self.training
        self.eval()
        model_dtype = next(self.planner.parameters()).dtype

        if segment_attention_mask is None:
            segment_attention_mask = segment_input_ids.ne(self.tokenizer.pad_token_id)
        if num_segments is None:
            num_segments = segment_attention_mask.any(dim=-1).sum(dim=-1)

        outputs = self.planner(
            input_ids=encoder_input_ids,
            use_cache=True,
            output_hidden_states=True,
            past_key_values=None,
            attention_mask=encoder_attention_mask,
        )
        past_key_values = outputs.past_key_values
        planner_attention_mask = encoder_attention_mask
        latent_embd = outputs.hidden_states[-1][:, -1, :].unsqueeze(1).to(model_dtype)
        latent_embd = self._apply_latent_projection(latent_embd)
        latent_embd = latent_embd.to(model_dtype)

        batch_size = encoder_input_ids.size(0)
        latent_logs = [[] for _ in range(batch_size)]
        max_segments = segment_input_ids.size(1)
        latent_index = 0
        aggregated_state = None
        decoder_state_history = None

        for segment_idx in range(max_segments):
            active_mask = num_segments > segment_idx
            if not active_mask.any():
                break

            raw_latent_chunk, last_step_latent, past_key_values, last_latent_index, planner_attention_mask = self._rollout_latent_chunk(
                latent_embd=latent_embd,
                past_key_values=past_key_values,
                start_latent_index=latent_index,
                planner_attention_mask=planner_attention_mask,
            )
            aggregated_state = self._aggregate_decoder_state(
                raw_latent_chunk=raw_latent_chunk,
                previous_state=aggregated_state,
                active_mask=active_mask,
            )
            decoder_state_history = self._append_decoder_state_history(
                decoder_state_history,
                aggregated_state,
            )
            current_segment_ids = segment_input_ids[active_mask, segment_idx]
            current_segment_mask = segment_attention_mask[active_mask, segment_idx]
            current_latent, current_latent_mask = self._build_decoder_context_prefix(
                current_state=aggregated_state,
                decoder_state_history=decoder_state_history,
                encoder_input_ids=encoder_input_ids,
                encoder_attention_mask=encoder_attention_mask,
                active_mask=active_mask,
            )

            _, explain_logits, _ = self._decode_segment_loss(
                current_latent,
                current_segment_ids,
                current_segment_mask,
                current_latent_mask,
            )
            token_logit_start = current_latent.size(1) - 1
            token_logits = explain_logits[
                ...,
                token_logit_start:token_logit_start + current_segment_ids.size(1),
                :,
            ]
            token_probs = torch.softmax(token_logits.float(), dim=-1)
            token_entropy = -(token_probs * torch.log_softmax(token_logits.float(), dim=-1)).sum(dim=-1)
            top5_indices = torch.topk(token_logits, k=5, dim=-1).indices
            argmax_ids = torch.argmax(token_logits, dim=-1)

            active_indices = active_mask.nonzero(as_tuple=False).view(-1)
            for local_idx, batch_idx in enumerate(active_indices):
                valid_len = int(current_segment_mask[local_idx].sum().item())
                target_ids = current_segment_ids[local_idx, :valid_len].tolist()
                pred_ids = argmax_ids[local_idx, :valid_len].tolist()
                position_top5 = [
                    [self.tokenizer.decode([int(tok)], skip_special_tokens=False) for tok in pos_top5]
                    for pos_top5 in top5_indices[local_idx, :valid_len]
                ]
                teacher_forced_inputs = [
                    f"<LATENT_SLOT_{slot_idx}>"
                    for slot_idx in range(current_latent.size(1))
                ]
                if valid_len > 1:
                    teacher_forced_inputs.extend(
                        self.tokenizer.decode([int(tok)], skip_special_tokens=False)
                        for tok in target_ids[:-1]
                    )
                teacher_forced_targets = [
                    self.tokenizer.decode([int(tok)], skip_special_tokens=False)
                    for tok in target_ids
                ]
                latent_logs[int(batch_idx.item())].append(
                    {
                        "latent_idx": segment_idx,
                        "latent_prefix_length": current_latent.size(1),
                        "decoded_text": self.tokenizer.decode(pred_ids, skip_special_tokens=True).strip(),
                        "target_text": self.tokenizer.decode(target_ids, skip_special_tokens=True).strip(),
                        "teacher_forced_inputs": teacher_forced_inputs,
                        "teacher_forced_targets": teacher_forced_targets,
                        "position_top5": position_top5,
                        "token_entropy_nats": token_entropy[local_idx, :valid_len].detach().cpu().tolist(),
                    }
                )

            if segment_idx == max_segments - 1:
                continue

            next_latent, past_key_values, planner_attention_mask = self._planner_step(
                latent_embd=last_step_latent,
                past_key_values=past_key_values,
                latent_index=last_latent_index,
                planner_attention_mask=planner_attention_mask,
            )

            continue_mask = (num_segments > (segment_idx + 1)).view(-1, 1, 1)
            latent_embd = torch.where(continue_mask, next_latent, latent_embd)
            latent_index = last_latent_index + 1

        if was_training:
            self.train()
        return latent_logs

    @torch.no_grad()
    def inf(
        self,
        encoder_input_ids: torch.LongTensor,
        encoder_attention_mask: Optional[torch.LongTensor] = None,
        max_new_tokens: int = 256,
        temperature: float = 0.1,
        top_k: int = 40,
        top_p: float = 0.95,
        do_sample: bool = True,
        max_latent_states: Optional[int] = None,
        answer_prefix: str = "The answer is:",
        lazy_decode: bool = False,
        sampling_seed: Optional[int] = None,
    ):
        self.eval()
        device = encoder_input_ids.device
        batch_size = encoder_input_ids.size(0)
        model_dtype = next(self.planner.parameters()).dtype
        if max_latent_states is None:
            max_latent_states = self.training_args.max_rollout_steps

        outputs = self.planner(
            input_ids=encoder_input_ids,
            use_cache=True,
            output_hidden_states=True,
            past_key_values=None,
            attention_mask=encoder_attention_mask,
        )
        past_key_values = outputs.past_key_values
        planner_attention_mask = encoder_attention_mask
        latent_embd = outputs.hidden_states[-1][:, -1, :].unsqueeze(1).to(model_dtype)
        latent_embd = self._apply_latent_projection(latent_embd)
        latent_embd = latent_embd.to(model_dtype)
        state_decodes = [[] for _ in range(batch_size)]
        state_token_ids = [[] for _ in range(batch_size)]
        pred_segments = [[] for _ in range(batch_size)]
        pred_tokens = [[] for _ in range(batch_size)]
        finished = [False] * batch_size
        answer_started = [False] * batch_size
        answer_start_positions = [None] * batch_size
        latent_index = 0
        aggregated_state = None
        decoder_state_history = None
        fixed_mode = self.segment_mode == "fixed_token"
        answer_prefix_ids = []
        if fixed_mode:
            answer_prefix_ids = self.tokenizer(
                answer_prefix,
                add_special_tokens=False,
                return_attention_mask=False,
            ).input_ids

        if lazy_decode and do_sample and sampling_seed is None:
            raise ValueError(
                "Sampled lazy decoding requires sampling_seed so later latent states "
                "use the same random stream as full decoding."
            )

        def find_subsequence(sequence, subsequence):
            if not subsequence or len(sequence) < len(subsequence):
                return None
            for start in range(len(sequence) - len(subsequence) + 1):
                if sequence[start:start + len(subsequence)] == subsequence:
                    return start
            return None

        for state_idx in range(max_latent_states):
            raw_latent_chunk, last_step_latent, past_key_values, last_latent_index, planner_attention_mask = self._rollout_latent_chunk(
                latent_embd=latent_embd,
                past_key_values=past_key_values,
                start_latent_index=latent_index,
                planner_attention_mask=planner_attention_mask,
            )
            active_mask = torch.tensor(
                [not item for item in finished],
                dtype=torch.bool,
                device=device,
            )
            aggregated_state = self._aggregate_decoder_state(
                raw_latent_chunk=raw_latent_chunk,
                previous_state=aggregated_state,
                active_mask=active_mask,
            )
            decoder_state_history = self._append_decoder_state_history(
                decoder_state_history,
                aggregated_state,
            )
            decoder_prefix, decoder_prefix_mask = self._build_decoder_context_prefix(
                current_state=aggregated_state,
                decoder_state_history=decoder_state_history,
                encoder_input_ids=encoder_input_ids,
                encoder_attention_mask=encoder_attention_mask,
            )

            state_generator = None
            if do_sample and sampling_seed is not None:
                state_generator = torch.Generator(device=device)
                state_generator.manual_seed(
                    (int(sampling_seed) + state_idx * 1_000_003) % (2**63 - 1)
                )

            probe_outcomes = ["full"] * batch_size
            if fixed_mode and lazy_decode:
                (
                    state_pred_tokens,
                    state_pred_text,
                    state_position_top5,
                    probe_outcomes,
                ) = self._decode_from_state_fixed_lazy(
                    decoder_prefix,
                    answer_prefix=answer_prefix,
                    answer_started=answer_started,
                    already_finished=finished,
                    state_attention_mask=decoder_prefix_mask,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    do_sample=do_sample,
                    generator=state_generator,
                )
                state_is_answer = [False] * batch_size
            elif fixed_mode:
                state_pred_tokens, state_pred_text, state_position_top5 = self._decode_from_state(
                    decoder_prefix,
                    state_attention_mask=decoder_prefix_mask,
                    max_new_tokens=self.fixed_token_count,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    do_sample=do_sample,
                    generator=state_generator,
                )
                state_is_answer = [False] * batch_size
            elif lazy_decode:
                (
                    state_pred_tokens,
                    state_pred_text,
                    state_position_top5,
                    state_is_answer,
                ) = self._decode_from_state_lazy(
                    decoder_prefix,
                    answer_prefix=answer_prefix,
                    state_attention_mask=decoder_prefix_mask,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    do_sample=do_sample,
                    generator=state_generator,
                )
            else:
                state_pred_tokens, state_pred_text, state_position_top5 = self._decode_from_state(
                    decoder_prefix,
                    state_attention_mask=decoder_prefix_mask,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    do_sample=do_sample,
                    generator=state_generator,
                )
                state_is_answer = [
                    answer_prefix.lower() in text.lower() for text in state_pred_text
                ]

            for batch_idx in range(batch_size):
                if finished[batch_idx]:
                    continue
                state_text = state_pred_text[batch_idx].strip()
                if probe_outcomes[batch_idx] != "rejected_prefix_only":
                    pred_tokens[batch_idx].extend(state_pred_tokens[batch_idx])
                if fixed_mode and not answer_started[batch_idx]:
                    answer_start = find_subsequence(
                        pred_tokens[batch_idx], answer_prefix_ids
                    )
                    if answer_start is not None:
                        answer_started[batch_idx] = True
                        answer_start_positions[batch_idx] = answer_start
                if fixed_mode:
                    state_is_answer[batch_idx] = answer_started[batch_idx]
                state_decodes[batch_idx].append({
                    "state_idx": state_idx,
                    "decoded_text": state_text,
                    "position_top5": state_position_top5[batch_idx],
                    "is_answer": state_is_answer[batch_idx],
                    "decoded_token_count": len(state_pred_tokens[batch_idx]),
                })
                state_token_ids[batch_idx].append(list(state_pred_tokens[batch_idx]))
                pred_segments[batch_idx].append(state_text)
                if fixed_mode and answer_started[batch_idx]:
                    answer_content_start = (
                        answer_start_positions[batch_idx] + len(answer_prefix_ids)
                    )
                    if self.tokenizer.eos_token_id in pred_tokens[batch_idx][answer_content_start:]:
                        finished[batch_idx] = True
                elif not fixed_mode and state_is_answer[batch_idx]:
                    finished[batch_idx] = True

            if all(finished) or state_idx == max_latent_states - 1:
                break

            latent_embd, past_key_values, planner_attention_mask = self._planner_step(
                latent_embd=last_step_latent,
                past_key_values=past_key_values,
                latent_index=last_latent_index,
                planner_attention_mask=planner_attention_mask,
            )
            latent_index = last_latent_index + 1

        if fixed_mode:
            pred_text = [
                self.tokenizer.decode(tokens, skip_special_tokens=True).strip()
                for tokens in pred_tokens
            ]
        else:
            pred_text = ["\n".join([seg for seg in segments if seg]).strip() for segments in pred_segments]
        return {
            "pred_token_ids": pred_tokens,
            "pred_text": pred_text,
            "pred_segments": pred_segments,
            "state_decodes": state_decodes,
            "state_token_ids": state_token_ids,
            "decoded_token_count": sum(
                state["decoded_token_count"]
                for sample_states in state_decodes
                for state in sample_states
            ),
        }

    def _decode_segment_loss(
        self,
        latent_embd: torch.Tensor,
        segment_input_ids: torch.LongTensor,
        segment_attention_mask: Optional[torch.LongTensor] = None,
        latent_attention_mask: Optional[torch.LongTensor] = None,
    ):
        explain_embds, explain_attention_mask, explain_labels = self._build_decoder_batch(
            latent_embd=latent_embd,
            segment_input_ids=segment_input_ids,
            segment_attention_mask=segment_attention_mask,
            latent_attention_mask=latent_attention_mask,
        )

        with autocast(dtype=torch.bfloat16):
            explain_outputs = self.decoder(
                inputs_embeds=explain_embds,
                attention_mask=explain_attention_mask,
                output_hidden_states=True,
            )

        explain_logits = explain_outputs.logits
        if self.model_args.decoder_path:
            explain_logits = self.pj_out(explain_logits)

        shift_explain_logits = explain_logits[..., :-1, :].contiguous()
        shift_explain_labels = explain_labels[..., 1:].contiguous()

        shift_explain_logits = shift_explain_logits.view(-1, shift_explain_logits.size(-1))
        shift_explain_labels = shift_explain_labels.view(-1)
        valid_token_count = int((shift_explain_labels != -100).sum().item())

        if valid_token_count == 0:
            segment_loss = explain_logits.new_zeros(())
        else:
            segment_loss = F.cross_entropy(
                shift_explain_logits,
                shift_explain_labels,
                ignore_index=-100,
                reduction="sum",
            )

        return segment_loss, explain_logits, valid_token_count

    def _build_decoder_batch(
        self,
        latent_embd: torch.Tensor,
        segment_input_ids: torch.LongTensor,
        segment_attention_mask: Optional[torch.LongTensor] = None,
        latent_attention_mask: Optional[torch.LongTensor] = None,
    ):
        if segment_attention_mask is None:
            segment_attention_mask = segment_input_ids.ne(self.tokenizer.pad_token_id)

        token_embeds = self.get_embd(self.planner, self.model_name)(segment_input_ids)
        explain_embds = torch.cat([latent_embd, token_embeds], dim=1)

        if self.model_args.decoder_path:
            explain_embds = self.pj_in(explain_embds)

        prefix_len = latent_embd.size(1)
        if latent_attention_mask is None:
            prefix_mask = torch.ones(
                (segment_attention_mask.size(0), prefix_len),
                dtype=segment_attention_mask.dtype,
                device=segment_attention_mask.device,
            )
        else:
            if latent_attention_mask.shape != (segment_attention_mask.size(0), prefix_len):
                raise ValueError(
                    "latent_attention_mask shape must match the decoder prefix: "
                    f"got {tuple(latent_attention_mask.shape)}, expected "
                    f"{(segment_attention_mask.size(0), prefix_len)}."
                )
            prefix_mask = latent_attention_mask.to(
                device=segment_attention_mask.device,
                dtype=segment_attention_mask.dtype,
            )
        explain_attention_mask = torch.cat([prefix_mask, segment_attention_mask], dim=1)

        prefix_labels = torch.full(
            (segment_input_ids.size(0), prefix_len),
            -100,
            dtype=segment_input_ids.dtype,
            device=segment_input_ids.device,
        )
        explain_labels = torch.cat([prefix_labels, segment_input_ids], dim=1)
        explain_labels = explain_labels.masked_fill(
            explain_labels == self.tokenizer.pad_token_id,
            -100,
        )
        return explain_embds, explain_attention_mask, explain_labels

    def _rollout_latent_chunk(
        self,
        latent_embd: torch.Tensor,
        past_key_values,
        start_latent_index: int,
        planner_attention_mask: Optional[torch.LongTensor],
    ):
        model_dtype = next(self.planner.parameters()).dtype
        latent_embd = latent_embd.to(model_dtype)
        latent_chunk = [latent_embd]
        current_latent = latent_embd
        current_latent_index = start_latent_index

        for _ in range(1, self.num_latent_for_a_step):
            current_latent, past_key_values, planner_attention_mask = self._planner_step(
                latent_embd=current_latent,
                past_key_values=past_key_values,
                latent_index=current_latent_index,
                planner_attention_mask=planner_attention_mask,
            )
            current_latent_index += 1
            latent_chunk.append(current_latent)

        return (
            torch.cat(latent_chunk, dim=1),
            current_latent,
            past_key_values,
            current_latent_index,
            planner_attention_mask,
        )

    @torch.no_grad()
    def debug_train_text_segments(
        self,
        encoder_input_ids: torch.LongTensor,
        segment_input_ids: torch.LongTensor,
        encoder_attention_mask: Optional[torch.LongTensor] = None,
        segment_attention_mask: Optional[torch.LongTensor] = None,
        num_segments: Optional[torch.LongTensor] = None,
    ):
        was_training = self.training
        self.eval()
        model_dtype = next(self.planner.parameters()).dtype

        if segment_attention_mask is None:
            segment_attention_mask = segment_input_ids.ne(self.tokenizer.pad_token_id)
        if num_segments is None:
            num_segments = segment_attention_mask.any(dim=-1).sum(dim=-1)

        outputs = self.planner(
            input_ids=encoder_input_ids,
            use_cache=True,
            output_hidden_states=True,
            past_key_values=None,
            attention_mask=encoder_attention_mask,
        )
        past_key_values = outputs.past_key_values
        planner_attention_mask = encoder_attention_mask
        latent_embd = outputs.hidden_states[-1][:, -1, :].unsqueeze(1).to(model_dtype)
        latent_embd = self._apply_latent_projection(latent_embd).to(model_dtype)

        logs = []
        max_segments = segment_input_ids.size(1)
        latent_index = 0
        aggregated_state = None
        decoder_state_history = None

        for segment_idx in range(max_segments):
            if int(num_segments[0].item()) <= segment_idx:
                break

            raw_latent_chunk, last_step_latent, past_key_values, last_latent_index, planner_attention_mask = self._rollout_latent_chunk(
                latent_embd=latent_embd,
                past_key_values=past_key_values,
                start_latent_index=latent_index,
                planner_attention_mask=planner_attention_mask,
            )
            active_mask = num_segments > segment_idx
            aggregated_state = self._aggregate_decoder_state(
                raw_latent_chunk=raw_latent_chunk,
                previous_state=aggregated_state,
                active_mask=active_mask,
            )
            decoder_state_history = self._append_decoder_state_history(
                decoder_state_history,
                aggregated_state,
            )
            current_latent, current_latent_mask = self._build_decoder_context_prefix(
                current_state=aggregated_state,
                decoder_state_history=decoder_state_history,
                encoder_input_ids=encoder_input_ids,
                encoder_attention_mask=encoder_attention_mask,
            )

            current_segment_ids = segment_input_ids[:, segment_idx]
            current_segment_mask = segment_attention_mask[:, segment_idx]
            segment_loss, explain_logits, valid_token_count = self._decode_segment_loss(
                current_latent,
                current_segment_ids,
                current_segment_mask,
                current_latent_mask,
            )

            valid_len = int(current_segment_mask[0].sum().item())
            target_ids = current_segment_ids[0, :valid_len].tolist()
            token_logit_start = current_latent.size(1) - 1
            token_logits = explain_logits[
                0,
                token_logit_start:token_logit_start + current_segment_ids.size(1),
                :,
            ]
            pred_ids = torch.argmax(token_logits, dim=-1)[:valid_len].tolist()
            logs.append(
                {
                    "step_idx": segment_idx,
                    "loss": float((segment_loss / max(valid_token_count, 1)).detach().float().item()),
                    "target_text": self.tokenizer.decode(target_ids, skip_special_tokens=True).strip(),
                    "pred_text": self.tokenizer.decode(pred_ids, skip_special_tokens=True).strip(),
                }
            )

            if segment_idx == max_segments - 1:
                continue

            latent_embd, past_key_values, planner_attention_mask = self._planner_step(
                latent_embd=last_step_latent,
                past_key_values=past_key_values,
                latent_index=last_latent_index,
                planner_attention_mask=planner_attention_mask,
            )
            latent_index = last_latent_index + 1

        if was_training:
            self.train()
        return logs

    def _forward_single_latent(
        self,
        encoder_input_ids: torch.LongTensor = None,
        segment_input_ids: torch.LongTensor = None,
        encoder_attention_mask: Optional[torch.LongTensor] = None,
        segment_attention_mask: Optional[torch.LongTensor] = None,
        num_segments: Optional[torch.LongTensor] = None,
    ):
        if segment_input_ids is None:
            raise ValueError("segment_input_ids is required for PLaT training.")

        if segment_attention_mask is None:
            segment_attention_mask = segment_input_ids.ne(self.tokenizer.pad_token_id)
        if num_segments is None:
            num_segments = segment_attention_mask.any(dim=-1).sum(dim=-1)

        outputs = self.planner(
            input_ids=encoder_input_ids,
            use_cache=True,
            output_hidden_states=True,
            past_key_values=None,
            attention_mask=encoder_attention_mask,
        )
        past_key_values = outputs.past_key_values
        planner_attention_mask = encoder_attention_mask
        latent_embd = outputs.hidden_states[-1][:, -1, :].unsqueeze(1)
        latent_embd = self._apply_latent_projection(latent_embd)

        total_loss = latent_embd.new_zeros(())
        total_valid_tokens = 0
        logits = None
        max_segments = segment_input_ids.size(1)

        for segment_idx in range(max_segments):
            active_mask = num_segments > segment_idx
            if not active_mask.any():
                break

            current_segment_ids = segment_input_ids[active_mask, segment_idx]
            current_segment_mask = segment_attention_mask[active_mask, segment_idx]
            current_latent = latent_embd[active_mask]

            segment_loss, logits, valid_token_count = self._decode_segment_loss(
                current_latent,
                current_segment_ids,
                current_segment_mask,
            )
            total_loss = total_loss + segment_loss
            total_valid_tokens += valid_token_count

            if segment_idx == max_segments - 1:
                continue

            planner_attention_mask = self._extend_attention_mask(planner_attention_mask)
            with autocast(dtype=torch.bfloat16):
                rollout_outputs = self.planner(
                    inputs_embeds=latent_embd,
                    use_cache=True,
                    output_hidden_states=True,
                    past_key_values=past_key_values,
                    attention_mask=planner_attention_mask,
                )
            past_key_values = rollout_outputs.past_key_values
            next_latent = rollout_outputs.hidden_states[-1][:, -1, :].unsqueeze(1)
            next_latent = self._apply_latent_projection(next_latent)

            continue_mask = (num_segments > (segment_idx + 1)).view(-1, 1, 1)
            latent_embd = torch.where(continue_mask, next_latent, latent_embd)

        if total_valid_tokens == 0:
            loss = total_loss
        else:
            loss = total_loss / float(total_valid_tokens)

        detached_loss = loss.detach() if isinstance(loss, torch.Tensor) else loss
        valid_token_count_tensor = torch.tensor(
            total_valid_tokens,
            device=loss.device,
            dtype=loss.dtype,
        )
        return {
            "loss": loss,
            "logits": logits,
            "segment_loss": detached_loss,
            "valid_token_count": valid_token_count_tensor,
        }

    def forward(
        self,
        encoder_input_ids: torch.LongTensor = None,
        segment_input_ids: torch.LongTensor = None,
        encoder_attention_mask: Optional[torch.LongTensor] = None,
        segment_attention_mask: Optional[torch.LongTensor] = None,
        num_segments: Optional[torch.LongTensor] = None,
        step: int = None,
        step_ratio: float = None
    ):
        if (
            self.num_latent_for_a_step == 1
            and self.state_aggregation_mode == "none"
            and self.latent_history_noise_std == 0.0
            and self.decoder_context_mode == "current"
        ):
            return self._forward_single_latent(
                encoder_input_ids=encoder_input_ids,
                segment_input_ids=segment_input_ids,
                encoder_attention_mask=encoder_attention_mask,
                segment_attention_mask=segment_attention_mask,
                num_segments=num_segments,
            )

        if segment_input_ids is None:
            raise ValueError("segment_input_ids is required for PLaT training.")

        if segment_attention_mask is None:
            segment_attention_mask = segment_input_ids.ne(self.tokenizer.pad_token_id)
        if num_segments is None:
            num_segments = segment_attention_mask.any(dim=-1).sum(dim=-1)

        outputs = self.planner(
            input_ids=encoder_input_ids,
            use_cache=True,
            output_hidden_states=True,
            past_key_values=None,
            attention_mask=encoder_attention_mask,
        )
        past_key_values = outputs.past_key_values
        planner_attention_mask = encoder_attention_mask
        latent_embd = outputs.hidden_states[-1][:, -1, :].unsqueeze(1)
        latent_embd = self._apply_latent_projection(latent_embd)

        total_loss = latent_embd.new_zeros(())
        total_valid_tokens = 0
        logits = None
        max_segments = segment_input_ids.size(1)
        latent_index = 0
        aggregated_state = None
        decoder_state_history = None

        for segment_idx in range(max_segments):
            active_mask = num_segments > segment_idx
            if not active_mask.any():
                break

            current_segment_ids = segment_input_ids[active_mask, segment_idx]
            current_segment_mask = segment_attention_mask[active_mask, segment_idx]
            raw_latent_chunk, last_step_latent, past_key_values, last_latent_index, planner_attention_mask = self._rollout_latent_chunk(
                latent_embd=latent_embd,
                past_key_values=past_key_values,
                start_latent_index=latent_index,
                planner_attention_mask=planner_attention_mask,
            )
            aggregated_state = self._aggregate_decoder_state(
                raw_latent_chunk=raw_latent_chunk,
                previous_state=aggregated_state,
                active_mask=active_mask,
            )
            decoder_state_history = self._append_decoder_state_history(
                decoder_state_history,
                aggregated_state,
            )
            current_latent, current_latent_mask = self._build_decoder_context_prefix(
                current_state=aggregated_state,
                decoder_state_history=decoder_state_history,
                encoder_input_ids=encoder_input_ids,
                encoder_attention_mask=encoder_attention_mask,
                active_mask=active_mask,
            )

            segment_loss, logits, valid_token_count = self._decode_segment_loss(
                current_latent,
                current_segment_ids,
                current_segment_mask,
                current_latent_mask,
            )
            total_loss = total_loss + segment_loss
            total_valid_tokens += valid_token_count

            if segment_idx == max_segments - 1:
                continue

            next_latent, past_key_values, planner_attention_mask = self._planner_step(
                latent_embd=last_step_latent,
                past_key_values=past_key_values,
                latent_index=last_latent_index,
                planner_attention_mask=planner_attention_mask,
            )

            continue_mask = (num_segments > (segment_idx + 1)).view(-1, 1, 1)
            latent_embd = torch.where(continue_mask, next_latent, latent_embd)
            latent_index = last_latent_index + 1

        if total_valid_tokens == 0:
            loss = total_loss
        else:
            loss = total_loss / float(total_valid_tokens)

        detached_loss = loss.detach() if isinstance(loss, torch.Tensor) else loss
        valid_token_count_tensor = torch.tensor(
            total_valid_tokens,
            device=loss.device,
            dtype=loss.dtype,
        )
        return {
            "loss": loss,
            "logits": logits,
            "segment_loss": detached_loss,
            "valid_token_count": valid_token_count_tensor,
        }
