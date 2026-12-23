#!/usr/bin/env bash
# run_gpu.sh -- the decision-13 GPU launcher.
#
# Usage:  run_gpu.sh --gpus 2[,3] [--timeout SECONDS] -- <command...>
#
# Runs <command> in its own process group with CUDA_VISIBLE_DEVICES set to the given GPUs, kills the
# whole group on exit / timeout / Ctrl-C (Ray started under the private RAY_TMPDIR dies with it), kills what is
# left of ours on those GPUs, and fails with rc 4 if a process of ours is still there after that (a failure of
# the command itself keeps its own exit code). While the command runs, a reaper does the same for orphans: a
# vLLM engine that outlives Ray would otherwise hold its GPU memory into the command's next GPU step. Refuses
# to start on a GPU that already has a compute process or more than 2048 MiB in use (rc 3). Otherwise
# the exit code is the command's. Pick free GPUs first with `check_env.py --pick-gpus N`.
set -uo pipefail
GPUS=""; TIMEOUT=0
while [ $# -gt 0 ]; do case "$1" in
  --gpus) GPUS=$2; shift 2;; --timeout) TIMEOUT=$2; shift 2;; --) shift; break;; *) echo "bad arg $1" >&2; exit 2;; esac; done
[ -n "$GPUS" ] || { echo "run_gpu.sh: --gpus required" >&2; exit 2; }
for g in ${GPUS//,/ }; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$g")
  procs=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$g" | wc -l)
  if [ "$used" -gt 2048 ] || [ "$procs" -gt 0 ]; then echo "run_gpu.sh: GPU $g busy (${used}MiB, $procs procs)" >&2; exit 3; fi
done
export CUDA_VISIBLE_DEVICES=$GPUS
export RAY_TMPDIR=${RAY_TMPDIR:-/tmp/ray_$$}; mkdir -p "$RAY_TMPDIR"
# Ray stops creating objects (and the trainer silently hangs) once the disk holding RAY_TMPDIR is >95% used, even
# with plenty of GB left on a big disk. Our objects are small; only refuse when it is really full.
export RAY_local_fs_capacity_threshold=${RAY_local_fs_capacity_threshold:-0.995}
export PYTHONDONTWRITEBYTECODE=1
setsid "$@" & CHILD=$!
# "Ours" means: in the session that setsid created for the child (all descendants inherit it),
# since every agent on this host shares one user account.
ours_on_gpus() {
  local g p
  for g in ${GPUS//,/ }; do
    for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$g"); do
      [ "$(ps -o sid= -p "$p" 2>/dev/null | tr -d ' ')" = "$CHILD" ] && echo "$p"
    done
  done | sort -u
}
# True while the parent chain of $1 leads to the command. A process that lost an ancestor is re-parented to init or
# to a subreaper such as slurmstepd; both are outside the session. Starting processes always have a live chain.
attached() {
  local p=$1 parent sid
  while [ "$p" != "$CHILD" ]; do
    read -r parent sid < <(ps -o ppid=,sid= -p "$p" 2>/dev/null) || return 1
    [ "$sid" = "$CHILD" ] || return 1
    p=$parent
  done
}
# Kill a process of ours that has been detached for three checks in a row: long enough for an engine that is
# shutting down normally after its parent, short enough to free the GPU before the next step's engine starts.
reap_orphans() {
  local p before="" once twice
  while sleep "${RUN_GPU_REAP_INTERVAL:-4}" </dev/null >/dev/null 2>&1; do
    once=""; twice=""
    for p in $(ours_on_gpus); do
      attached "$p" && continue
      case " $before " in
        *" $p:2 "*) echo "run_gpu.sh: orphaned pid $p of our session on GPUs $GPUS, killing" >&2; kill -KILL "$p" 2>/dev/null ;;
        *" $p:1 "*) twice="$twice $p:2" ;;
        *) once="$once $p:1" ;;
      esac
    done
    before="$once$twice"
  done
}
reap_orphans & REAPER=$!
cleanup() {
  kill "$REAPER" 2>/dev/null
  kill -TERM -- -"$CHILD" 2>/dev/null; sleep 3; kill -KILL -- -"$CHILD" 2>/dev/null
  # never ray stop --force here: it kills every Ray process of this user host-wide
  # (the process-group kill above already covers Ray started under the private RAY_TMPDIR)
  rm -rf "$RAY_TMPDIR"
  # Give the CUDA context a grace period to be released, then kill what is left and wait for it to go.
  local p ours=""
  for _ in 1 2 3 4 5 6 7 8 9 10; do sleep 2; ours=$(ours_on_gpus); [ -z "$ours" ] && return; done
  for p in $ours; do
    echo "run_gpu.sh: leftover pid $p of our session on GPUs $GPUS, killing" >&2; kill -KILL "$p" 2>/dev/null
  done
  for _ in 1 2 3 4 5 6 7 8 9 10; do sleep 2; ours=$(ours_on_gpus); [ -z "$ours" ] && return; done
  LEFT=1
}
trap 'cleanup; exit 130' INT TERM
# The watchdog runs in its own process group so that killing it also kills its `sleep`; an orphaned
# sleep would keep the caller's stdout/stderr pipe open until the full timeout elapsed.
if [ "$TIMEOUT" -gt 0 ]; then
  setsid bash -c 'sleep "$1"; echo "run_gpu.sh: timeout after $1s" >&2; kill -TERM -- -"$2" 2>/dev/null' _ "$TIMEOUT" "$CHILD" </dev/null & WATCH=$!
fi
wait "$CHILD"; RC=$?
[ -n "${WATCH:-}" ] && { kill -- -"$WATCH" 2>/dev/null; kill "$WATCH" 2>/dev/null; }
LEFT=0; cleanup
if [ "$LEFT" = 1 ]; then
  echo "run_gpu.sh: FAILED cleanup contract" >&2
  [ "$RC" = 0 ] && exit 4
fi
exit $RC
