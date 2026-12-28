#!/usr/bin/env bash
# Source this file to select the RTX 5090 and the isolated JetSpec environment.
export PROFILE_SPEC_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export JETSPEC_REPO="$PROFILE_SPEC_ROOT/third_party/JetSpec"
source "$PROFILE_SPEC_ROOT/.venv/bin/activate"
export PATH="$HOME/.local/bin:$PATH"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
if [[ -z "${PROFILE_SPEC_GPU_UUID:-}" ]]; then
  PROFILE_SPEC_GPU_UUID="$(nvidia-smi --query-gpu=name,uuid --format=csv,noheader | awk -F ', ' '/RTX 5090/ {print $2; exit}')"
fi
if [[ -z "$PROFILE_SPEC_GPU_UUID" ]]; then
  printf '%s\n' 'No RTX 5090 found; set PROFILE_SPEC_GPU_UUID explicitly.' >&2
  return 1
fi
export CUDA_VISIBLE_DEVICES="$PROFILE_SPEC_GPU_UUID"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export JETSPEC_MODEL="${PROFILE_SPEC_MODEL:-$HOME/models/Qwen3-8B}"
export JETSPEC_DRAFT_HEAD="${PROFILE_SPEC_DRAFT_HEAD:-$HOME/models/jetspec-qwen3-8b}"
export JETSPEC_BACKEND=triton_paged_tree_cudagraph
# Fusing GEMMs copies projection weights into several verify stacks.
# Start without these copies on a 32 GiB card.
export JETSPEC_FUSE_GEMMS=0
export TOKENIZERS_PARALLELISM=false
