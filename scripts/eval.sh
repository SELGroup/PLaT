#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON=${PYTHON:-python}
MODEL_NAME_OR_PATH=${MODEL_NAME_OR_PATH:-meta-llama/Llama-3.2-1B-Instruct}
CKPT_DIR=${CKPT_DIR:?Set CKPT_DIR to a trained PLaT checkpoint directory}
DATA_PATH=${DATA_PATH:-$ROOT_DIR/data/gsm_test.json}
DATA_NAME=${DATA_NAME:-gsm8k}
SAVE_DIR=${SAVE_DIR:-$ROOT_DIR/outputs/eval}
MODE=${MODE:-sample}
BATCH_SIZE=${BATCH_SIZE:-32}
MODEL_MAX_LENGTH=${MODEL_MAX_LENGTH:-512}
K=${K:-128}
REPORT_KS=${REPORT_KS:-1,32,64,128}
TEMPERATURE=${TEMPERATURE:-0.9}
TOP_K=${TOP_K:-0}
TOP_P=${TOP_P:-1.0}
EVAL_SEED=${EVAL_SEED:-123}
LAZY_DECODE=${LAZY_DECODE:-False}
INDEPENDENT_STATE_RNG=${INDEPENDENT_STATE_RNG:-False}
SAMPLE_CHUNK_SIZE=${SAMPLE_CHUNK_SIZE:-1}
MAX_TEST_SAMPLES=${MAX_TEST_SAMPLES:-}

case "$MODE" in
  sample)
    DO_SAMPLE=True
    if [[ "${LAZY_DECODE,,}" == "true" ]]; then
      INDEPENDENT_STATE_RNG=True
    fi
    ;;
  greedy)
    K=1
    REPORT_KS=1
    DO_SAMPLE=False
    ;;
  *)
    echo "Unknown MODE=$MODE. Expected sample or greedy." >&2
    exit 2
    ;;
esac

LIMIT_ARGS=()
if [[ -n "$MAX_TEST_SAMPLES" ]]; then
  LIMIT_ARGS=(--max_test_samples "$MAX_TEST_SAMPLES")
fi

cd "$ROOT_DIR"
"$PYTHON" eval.py \
  --model_name_or_path "$MODEL_NAME_OR_PATH" \
  --data_name "$DATA_NAME" \
  --data_path "$DATA_PATH" \
  --output_dir "$SAVE_DIR" \
  --ckpt_dir "$CKPT_DIR" \
  --batch_size "$BATCH_SIZE" \
  --model_max_length "$MODEL_MAX_LENGTH" \
  --lora_init \
  --bf16 \
  --seed "$EVAL_SEED" \
  --eval_seed "$EVAL_SEED" \
  --k "$K" \
  --report_ks "$REPORT_KS" \
  --do_sample "$DO_SAMPLE" \
  --temperature "$TEMPERATURE" \
  --top_k "$TOP_K" \
  --top_p "$TOP_P" \
  --lazy_decode "$LAZY_DECODE" \
  --independent_state_rng "$INDEPENDENT_STATE_RNG" \
  --sample_chunk_size "$SAMPLE_CHUNK_SIZE" \
  "${LIMIT_ARGS[@]}"
