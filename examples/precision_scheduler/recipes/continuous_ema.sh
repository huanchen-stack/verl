#!/usr/bin/env bash
# recipes/continuous_ema.sh -- online EMA policy: a watcher sidecar rebuilds the lookup-table policy
# after every completed rollout while the runner (rollout-only or full step) reloads it each rollout.
#
# Collapses the four archived copies of the pattern (dynamic_tail8k run_continuous_ema30.sh,
# full_rl_policy_matrix run_ema_full_rl.sh, hardmath run_dynamic_ema_training.sh, b32_16k_sensitivity
# run_ema_fullstep_lane.sh): watcher --initialize-only (writes policy revision 0) -> watcher in the
# background -> runner in its own process group with precision_scheduler.reload_policy_each_rollout=true
# -> fail-closed poll: if the watcher dies before online_ema_state.json reports completed_steps >= steps,
# the runner is killed and the recipe exits 1 (the rollout must never continue on a stale policy).
#
# Usage:  RUN_DIR=... MODEL_KEY=... INITIAL_BATCH=64 RESPONSE_CAP=24576 TOTAL_STEPS=30 \
#           BF_TRACE=<bf16 baseline trace> W4_CONT_TRACE=<tail-W4 continuation trace> [W4_TRACE=<w4 baseline>] HEATMAP=<heatmap.json> \
#           [DOWNSTREAM_SLOPE=0] [EMA_ALPHA=0.2] [RUNNER=rollout_only|full_step] recipes/continuous_ema.sh [overrides...]
# INITIAL_BATCH is the single batch knob: the watcher gets --batch INITIAL_BATCH and both runners get
# TRAIN_BATCH_SIZE = INITIAL_BATCH * DP_SIZE / ROLLOUT_N (ROLLOUT_N default 4; INITIAL_BATCH must be divisible). A
# TRAIN_BATCH_SIZE that disagrees is refused (the watcher would count steps in a different cohort size
# than the trainer submits).
# DP_SIZE (default 1) runs DP_SIZE data-parallel trainer ranks and vLLM replicas on DP_SIZE GPUs: every
# replica serves its own INITIAL_BATCH requests per step (verl assigns them round-robin), the watcher
# counts steps and learns from replica 0's trace (other replicas' cohorts carry request ids it cannot
# resolve and are skipped), and every replica reloads the same policy. trainer.balance_batch is turned
# on so the trainer ranks split the tokens evenly.
# The watcher is the C6 CLI `python -m verl.experimental.precision_scheduler.cli watch-ema`; WATCHER_CMD
# overrides the whole command (tests use a stub), RUNNER_CMD overrides the runner command.
# DRY_RUN=1 prints the watcher command line and the runner's override list without launching anything.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${here}/../common.sh"

: "${RUN_DIR:?set RUN_DIR}"
steps="${TOTAL_STEPS:-30}"
batch="${INITIAL_BATCH:-64}"
rollout_n="${ROLLOUT_N:-4}"
[[ "${batch}" =~ ^[0-9]+$ && "${rollout_n}" =~ ^[0-9]+$ && "${rollout_n}" -gt 0 ]] || ps_die "INITIAL_BATCH / ROLLOUT_N must be positive integers"
(( batch % rollout_n == 0 )) || ps_die "INITIAL_BATCH=${batch} is not divisible by ROLLOUT_N=${rollout_n}"
dp_size="${DP_SIZE:-1}"
[[ "${dp_size}" =~ ^[0-9]+$ && "${dp_size}" -gt 0 ]] || ps_die "DP_SIZE must be a positive integer"
train_batch_size=$((batch * dp_size / rollout_n))
if [[ -n "${TRAIN_BATCH_SIZE:-}" && "${TRAIN_BATCH_SIZE}" != "${train_batch_size}" ]]; then
  ps_die "TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE} disagrees with INITIAL_BATCH=${batch} / ROLLOUT_N=${rollout_n} = ${train_batch_size}"
fi
cap="${RESPONSE_CAP:-24576}"
runner="${RUNNER:-rollout_only}"
policy_path="${POLICY_PATH:-${RUN_DIR}/policy.json}"
ps="actor_rollout_ref.rollout.precision_scheduler"

if [[ -n "${WATCHER_CMD:-}" ]]; then
  read -r -a watcher <<<"${WATCHER_CMD}"
else
  : "${BF_TRACE:?set BF_TRACE (pure-BF16 baseline request-lifetime trace)}"
  : "${HEATMAP:?set HEATMAP (profiler heatmap.json)}"
  # Second calibration path: W4_CONT_TRACE (calibrate_tail_w4.sh: one W4 group per cut) and/or the legacy
  # W4_TRACE (pure-W4 baseline = the cut-0 group). At least one is required.
  [[ -n "${W4_CONT_TRACE:-}" || -n "${W4_TRACE:-}" ]] || ps_die "set W4_CONT_TRACE (tail-W4 continuation trace) and/or W4_TRACE (pure-W4 baseline trace)"
  watcher=("${PS_PYTHON}" -m verl.experimental.precision_scheduler.cli watch-ema
    --batch "${batch}" --cap "${cap}" --run-dir "${RUN_DIR}" --policy "${policy_path}" --steps "${steps}"
    --bf-trace "${BF_TRACE}" --heatmap "${HEATMAP}"
    --update "${EMA_UPDATE:-weighted}" --alpha "${EMA_ALPHA:-0.2}" --prior-weight "${EMA_PRIOR_WEIGHT:-32}"
    --alpha-min "${EMA_ALPHA_MIN:-0.05}" --max-step-tokens "${EMA_MAX_STEP_TOKENS:-2000}" --rho "${EMA_RHO:-0.9}" --w4-share-tokens "${EMA_W4_SHARE_TOKENS:-0}"
    --downstream-slope "${DOWNSTREAM_SLOPE:-0}")
  # Online BF16 line (same weighted update as the W4 groups; off by default, see online_ema.py caveat).
  [[ "${EMA_BF16_ONLINE:-0}" == "1" ]] && watcher+=(--bf16-online)
  [[ -n "${EMA_BF16_PRIOR_WEIGHT:-}" ]] && watcher+=(--bf16-prior-weight "${EMA_BF16_PRIOR_WEIGHT}")
  [[ "${EMA_BF16_PROBE_EVERY:-0}" != "0" ]] && watcher+=(--bf16-probe-every "${EMA_BF16_PROBE_EVERY}")
  [[ -n "${W4_CONT_TRACE:-}" ]] && watcher+=(--w4-cont-trace "${W4_CONT_TRACE}")
  [[ -n "${W4_MIN_CUT:-}" ]] && watcher+=(--w4-min-cut "${W4_MIN_CUT}")
  [[ "${EMA_UNCONDITIONAL:-0}" == "1" ]] && watcher+=(--unconditional)
  [[ -n "${W4_TRACE:-}" ]] && watcher+=(--w4-trace "${W4_TRACE}")
  if [[ -n "${WATCHER_EXTRA_ARGS:-}" ]]; then read -r -a extra <<<"${WATCHER_EXTRA_ARGS}"; watcher+=("${extra[@]}"); fi
fi

runner_env=(RUN_DIR="${RUN_DIR}" INITIAL_BATCH="${batch}" TRAIN_BATCH_SIZE="${train_batch_size}" ROLLOUT_N="${rollout_n}"
  RESPONSE_CAP="${cap}" TOTAL_STEPS="${steps}" POLICY="${policy_path}" PROJECT_NAME="${PROJECT_NAME:-continuous_ema}")
# The trainer waits (up to POLICY_BARRIER_TIMEOUT_S) before each rollout until the watcher advanced
# calibration.policy_revision; 0 would let a rollout run on a stale revision (config.md).
runner_overrides=(
  "${ps}.reload_policy_each_rollout=true"
  "${ps}.policy_barrier_timeout_s=${POLICY_BARRIER_TIMEOUT_S:-600}"
)
if (( dp_size > 1 )); then
  runner_overrides+=("trainer.n_gpus_per_node=${dp_size}" "trainer.balance_batch=True")
  if [[ "${TRAINER:-megatron}" == "fsdp2" ]]; then
    runner_overrides+=("actor_rollout_ref.actor.fsdp_config.fsdp_size=${dp_size}" "actor_rollout_ref.ref.fsdp_config.fsdp_size=${dp_size}")
  fi
fi
runner_overrides+=("$@")
if [[ -n "${RUNNER_CMD:-}" ]]; then
  read -r -a runner_cmd <<<"${RUNNER_CMD}"
else
  case "${runner}" in
    rollout_only|full_step) runner_cmd=(bash "${here}/${runner}.sh") ;;
    *) ps_die "unknown RUNNER '${runner}' (rollout_only | full_step)" ;;
  esac
fi

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  printf 'WATCHER\t%s\n' "${watcher[*]}"
  # The runner's dry run needs the policy file to exist (POLICY=<file>.json is validated).
  mkdir -p "$(dirname "${policy_path}")"; [[ -e "${policy_path}" ]] || echo '{}' >"${policy_path}"
  env "${runner_env[@]}" DRY_RUN=1 "${runner_cmd[@]}" "${runner_overrides[@]}"
  exit 0
fi

# Resume after preemption (ALLOW_RESUME=1 on a started run): rewind the watcher's inputs to the last
# checkpoint k, continue vLLM's rollout index at k + 1, and let the trainer resume from global_step_k.
# With no checkpoint yet, k = 0 and the run restarts from scratch with clean artefacts.
if [[ "${ALLOW_RESUME:-0}" == "1" && -e "${RUN_DIR}/STARTED" && ! -e "${RUN_DIR}/COMPLETE" ]]; then
  resume_step=0
  # Read the trainer's own tracker, not the newest global_step_* directory: a job killed while saving leaves a
  # partial directory that resume_mode=auto ignores, and the watcher must rewind to the step the trainer resumes from.
  tracker="${RUN_DIR}/checkpoints/latest_checkpointed_iteration.txt"
  if [[ -s "${tracker}" ]]; then resume_step="$(tr -d '[:space:]' <"${tracker}")"; fi
  [[ "${resume_step}" =~ ^[0-9]+$ ]] || ps_die "unreadable checkpoint tracker ${tracker}: '${resume_step}'"
  echo "continuous_ema: resuming ${RUN_DIR} from step ${resume_step}" >&2
  "${PS_PYTHON}" -m verl.experimental.precision_scheduler.cli rewind-run --run-dir "${RUN_DIR}" --step "${resume_step}" --batch "${batch}"
  export VLLM_DUAL_PRECISION_ROLLOUT_INDEX_START="${resume_step}"
  runner_overrides+=("trainer.resume_mode=auto")
  rm -f "${RUN_DIR}/FAILED"
fi

mkdir -p "${RUN_DIR}/traces" "${RUN_DIR}/logs"
"${watcher[@]}" --initialize-only
[[ -f "${policy_path}" ]] || ps_die "watcher --initialize-only did not write ${policy_path}"

"${watcher[@]}" >"${RUN_DIR}/logs/online_ema_watcher.log" 2>&1 &
watcher_pid=$!
# The runner stays in this recipe's own process group (decision 13: run_gpu.sh's group kill and
# leftover check must still cover the trainer); kill_runner walks the descendants instead.
env "${runner_env[@]}" "${runner_cmd[@]}" "${runner_overrides[@]}" &
runner_pid=$!

completed_steps() {
  local state="${RUN_DIR}/online_ema_state.json"
  [[ -f "${state}" ]] || { echo 0; return; }
  "${PS_PYTHON}" -c 'import json,sys; print(int(json.load(open(sys.argv[1])).get("completed_steps", 0)))' "${state}" 2>/dev/null || echo 0
}
descendants() {  # depth-first list of $1 and every descendant pid
  local pid="$1" child
  for child in $(pgrep -P "${pid}" 2>/dev/null); do descendants "${child}"; done
  echo "${pid}"
}
kill_runner() {
  local pids; pids="$(descendants "${runner_pid}")"
  kill -INT ${pids} 2>/dev/null || true
  for _ in 1 2 3 4 5; do kill -0 "${runner_pid}" 2>/dev/null || break; sleep 1; done
  pids="$(descendants "${runner_pid}")"
  kill -KILL ${pids} 2>/dev/null || true
  wait "${runner_pid}" 2>/dev/null || true
}
cleanup() {
  if kill -0 "${watcher_pid}" 2>/dev/null; then kill "${watcher_pid}" 2>/dev/null || true; wait "${watcher_pid}" 2>/dev/null || true; fi
  if kill -0 "${runner_pid}" 2>/dev/null; then kill_runner; fi
}
trap cleanup EXIT

while kill -0 "${runner_pid}" 2>/dev/null; do
  if ! kill -0 "${watcher_pid}" 2>/dev/null; then
    completed="$(completed_steps)"
    if (( completed < steps )); then
      echo "FATAL: EMA watcher exited at revision ${completed}/${steps}; terminating the runner" >&2
      kill_runner
      printf 'watcher_exited_early completed=%s steps=%s\n' "${completed}" "${steps}" >"${RUN_DIR}/FAILED"
      exit 1
    fi
  fi
  sleep "${POLL_SECONDS:-2}"
done
wait "${runner_pid}"; runner_rc=$?
wait "${watcher_pid}" 2>/dev/null || true
trap - EXIT
completed="$(completed_steps)"
if (( runner_rc != 0 )); then
  echo "runner exited with rc=${runner_rc}" >&2
  exit "${runner_rc}"
fi
if (( completed < steps )); then
  echo "FATAL: runner finished but the watcher consumed only ${completed}/${steps} steps" >&2
  printf 'watcher_incomplete completed=%s steps=%s\n' "${completed}" "${steps}" >"${RUN_DIR}/FAILED"
  exit 1
fi
touch "${RUN_DIR}/CONTINUOUS_EMA_COMPLETE"
