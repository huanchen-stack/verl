#!/usr/bin/env bash
# activate.sh -- point `import vllm` / `import verl` at the two Tail-W4 forks. Host-agnostic.
#
# Usage:  [VLLM_ROOT=...] [VERL_ROOT=...] [PYTHON_BIN=...] source scripts/precision_scheduler/env/activate.sh
#
#   VERL_ROOT   verl fork checkout (default: the repo this script lives in)
#   VLLM_ROOT   vLLM fork checkout (default: $TAILW4_HOME/third_party/vllm, else ../vllm next to VERL_ROOT)
#   PYTHON_BIN  interpreter of the environment built by tailw4-release/setup.sh (default: python3 on PATH)
#   EXTRA_PYTHONPATH  optional extra entries appended after the two forks
#
# The forks go first on PYTHONPATH, so they win over any installed vllm/verl in site-packages. If the
# environment ships pip CUDA libraries (nvidia/cu13, cudnn, nccl), they are put first on LD_LIBRARY_PATH:
# transformer_engine needs the pip libcublasLt, not an older system copy (see ENVIRONMENT.md).
#
# Contract consumed by check_env.py: PS_ENV, VLLM_ROOT, VERL_ROOT, PYTHON_BIN, PYTHONPATH, LD_LIBRARY_PATH.
_here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PS_ENV=clean
VERL_ROOT=${VERL_ROOT:-$(cd "$_here/../../.." && pwd)}
if [ -z "${VLLM_ROOT:-}" ]; then
  if [ -n "${TAILW4_HOME:-}" ] && [ -d "$TAILW4_HOME/third_party/vllm" ]; then VLLM_ROOT=$TAILW4_HOME/third_party/vllm
  else VLLM_ROOT=$(cd "$VERL_ROOT/.." && pwd)/vllm; fi
fi
PYTHON_BIN=${PYTHON_BIN:-$(command -v python3)}
for _d in "$VERL_ROOT/verl" "$VLLM_ROOT/vllm"; do
  [ -d "$_d" ] || { echo "activate.sh: missing $_d (set VERL_ROOT / VLLM_ROOT)" >&2; return 1 2>/dev/null || exit 1; }
done
export PS_ENV VLLM_ROOT VERL_ROOT PYTHON_BIN
_SP=$("$PYTHON_BIN" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
_LIBS=""
for _l in nvidia/cu13/lib nvidia/cudnn/lib nvidia/nccl/lib; do [ -d "$_SP/$_l" ] && _LIBS="$_LIBS$_SP/$_l:"; done
export LD_LIBRARY_PATH="${_LIBS}${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$VLLM_ROOT:$VERL_ROOT${EXTRA_PYTHONPATH:+:$EXTRA_PYTHONPATH}"
export PATH="$(dirname "$PYTHON_BIN"):$PATH"
export CUDA_DEVICE_MAX_CONNECTIONS=1 TOKENIZERS_PARALLELISM=false
unset _here _d _l _SP _LIBS
