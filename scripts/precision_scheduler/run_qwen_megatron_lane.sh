#!/usr/bin/env bash
# Qwen3.5-9B RL-step lane on Megatron TP1: bf16 baseline -> w4 baseline -> calibration -> EMA.
#
#   source ~/rl_env.sh && bash run_qwen_megatron_lane.sh
#   STAGES="bf16" bash run_qwen_megatron_lane.sh     # one stage at a time
#
# Megatron is the trainer (decision 10); every FSDP2 result from this host is deprecated.
# Batch 32 (8 prompts x 4 samples), cap 24576. Baselines 16 steps; EMA 21 (16 + 5 for the
# policy to adapt). Steps 1-5 are Megatron warm-up (TE/JIT) and are excluded downstream.
set -uo pipefail

VERL_PS=${VERL_PS:-$HOME/verl-ps}
VLLM_PS=${VLLM_PS:-$HOME/vllm-ps}
DATA_DIR=${DATA_DIR:-$HOME/ps_data/gsm8k_messages_2048}
RUN_ROOT=${RUN_ROOT:-$HOME/ps_runs/qwen_megatron}
HEAT=${HEAT:-$HOME/experiments/qwen35_9b_fastpath_heatmap}
CAL=${CAL:-$RUN_ROOT/calibration}
STAGES=${STAGES:-"bf16 w4 calib ema"}
# NVFP4 arm (STAGES="nvfp4 calib_nvfp4 ema_nvfp4"): same dual-precision runtime, ModelOpt
# NVFP4 shadow instead of the AutoRound W4A16 one. Reuses the bf16 baseline and calibration.
NVFP4_MODEL=${NVFP4_MODEL:-AxionML/Qwen3.5-9B-NVFP4}
HEAT_NVFP4=${HEAT_NVFP4:-$HEAT/heatmap_nvfp4.json}
CAP=${CAP:-24576}
STEPS=${STEPS:-16}
EMA_STEPS=${EMA_STEPS:-21}
# Downstream training cost per sampled token, required by decision 10(c) before any EMA run.
# Fitted with `cli.py fit-downstream --kind metrics` on this lane's own Megatron rows (bf16 and
# w4a16 pooled, steps 6-16, n=22): 5.77e-4 s/token, intercept -2.7 s, R2 0.746. Leaving this at
# 0 makes the cost model blind to token inflation, which is the dominant effect at this cap.
DOWNSTREAM_SLOPE=${DOWNSTREAM_SLOPE:-0.000577}

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PYTHONPATH="$VLLM_PS:$VERL_PS${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export VLLM_LOGGING_LEVEL=${VLLM_LOGGING_LEVEL:-INFO}
export TRAINER=megatron
# sm_120 + Qwen3.5's 256-wide heads: TE's cuDNN fused-attention backend has no kernel for this
# shape, but the automatic selector still picks it for packed batches and the kernel dies with an
# illegal memory access in the log-prob pass. FlashAttention 2.8.3 handles the shape at 26624.
export ATTENTION_BACKEND=${ATTENTION_BACKEND:-flash}
mkdir -p "$RUN_ROOT"

run_stage() {  # name policy int4path steps extra...
    local name=$1 policy=$2 int4=$3 steps=$4; shift 4
    local dir="$RUN_ROOT/$name"
    [ -f "$dir/COMPLETE" ] && { echo "[lane] $name already COMPLETE"; return 0; }
    local rt="$HOME/rt/q$(echo "$name" | tr -d 'aeiou_')"; rm -rf "$rt"; mkdir -p "$rt"
    echo "[lane] === $name ($steps steps) -> $dir ==="
    RUN_DIR="$dir" RAY_TMPDIR="$rt" MODEL_KEY=qwen3_5_9b POLICY="$policy" \
      INT4_MODEL_PATH="$int4" EXPERIMENT_NAME="$name" PROJECT_NAME=qwen_megatron \
      DATA_DIR="$DATA_DIR" TRAIN_BATCH_SIZE=8 ROLLOUT_N=4 RESPONSE_CAP="$CAP" \
      TOTAL_STEPS="$steps" SAVE_FREQ=-1 \
      bash "$VERL_PS/examples/precision_scheduler/recipes/full_step.sh" "$@"
    echo "[lane] $name exit=$?"
}

for stage in $STAGES; do
  case "$stage" in
    bf16) run_stage bf16 bf16 "" "$STEPS" ;;
    w4)   run_stage w4a16 full_w4 "" "$STEPS" ;;
    nvfp4) run_stage nvfp4 full_w4 "$NVFP4_MODEL" "$STEPS" ;;
    calib|calib_nvfp4)
        case "$stage" in calib) precisions="bf16 w4a16";; *) precisions="nvfp4";; esac
        for p in $precisions; do
            d="$CAL/$p"; [ -f "$d/COMPLETE" ] && continue
            rt="$HOME/rt/qcal$(echo $p | tr -d 'aeiou')"; rm -rf "$rt"; mkdir -p "$rt"
            echo "[lane] === calibration $p (128 distinct requests, no groups) ==="
            case "$p" in bf16) pol=bf16; shadow="";; nvfp4) pol=full_w4; shadow="$NVFP4_MODEL";; *) pol=full_w4; shadow="";; esac
            RUN_DIR="$d" RAY_TMPDIR="$rt" MODEL_KEY=qwen3_5_9b POLICY="$pol" INT4_MODEL_PATH="$shadow" \
              EXPERIMENT_NAME="calib_$p" PROJECT_NAME=qwen_megatron_calib DATA_DIR="$DATA_DIR" \
              TRAIN_BATCH_SIZE=128 ROLLOUT_N=1 RESPONSE_CAP="$CAP" TOTAL_STEPS=1 SAVE_FREQ=-1 \
              bash "$VERL_PS/examples/precision_scheduler/recipes/rollout_only.sh"
            echo "[lane] calibration $p exit=$?"
        done ;;
    ema|ema_nvfp4)
        case "$stage" in
          ema) arm=w4a16; shadow=""; heat="$HEAT/heatmap.json";;
          *)   arm=nvfp4; shadow="$NVFP4_MODEL"; heat="$HEAT_NVFP4";;
        esac
        d="$RUN_ROOT/ema_$arm"
        [ -f "$d/COMPLETE" ] && { echo "[lane] ema already COMPLETE"; continue; }
        rt="$HOME/rt/qema$arm"; rm -rf "$rt"; mkdir -p "$rt"
        echo "[lane] === EMA scheduler ($EMA_STEPS steps) ==="
        RUN_DIR="$d" RAY_TMPDIR="$rt" MODEL_KEY=qwen3_5_9b EXPERIMENT_NAME="ema_$arm" INT4_MODEL_PATH="$shadow" \
          PROJECT_NAME=qwen_megatron DATA_DIR="$DATA_DIR" INITIAL_BATCH=32 ROLLOUT_N=4 \
          RESPONSE_CAP="$CAP" TOTAL_STEPS="$EMA_STEPS" SAVE_FREQ=-1 RUNNER=full_step \
          DOWNSTREAM_SLOPE="$DOWNSTREAM_SLOPE" \
          BF_TRACE="$CAL/bf16/traces/request_lifetimes_replica000_node000.jsonl" \
          W4_TRACE="$CAL/$arm/traces/request_lifetimes_replica000_node000.jsonl" \
          HEATMAP="$heat" \
          bash "$VERL_PS/examples/precision_scheduler/recipes/continuous_ema.sh"
        echo "[lane] ema exit=$?" ;;
  esac
done
echo "[lane] done"
