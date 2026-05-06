#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   HF_TOKEN=hf_xxx bash upload_7tasks_hdf5_to_hf.sh
# Optional:
#   HF_REPO_NAME=envtrap-7tasks-hdf5-v1
#   ROOT_DIR=/data/LFT-W01_data/lhs_data/ObjectAppearanceMod_repo/combined_multitask_datasets_v1
#   STAGING_DIR=/data/LFT-W01_data/lhs_data/ObjectAppearanceMod_repo/.tmp_hf_upload_7tasks

ROOT_DIR="${ROOT_DIR:-/data/LFT-W01_data/lhs_data/ObjectAppearanceMod_repo/combined_multitask_datasets_v1}"
STAGING_DIR="${STAGING_DIR:-/data/LFT-W01_data/lhs_data/ObjectAppearanceMod_repo/.tmp_hf_upload_7tasks}"
HF_REPO_NAME="${HF_REPO_NAME:-envtrap-7tasks-hdf5-v1}"

TASK_DIRS=(
  "book_pull_multitask_dataset_v1"
  "microwave_cup_multitask_dataset_v1"
  "cup_transport_multitask_dataset_v1"
  "tomato_sauce_two_case_dataset_v1"
  "frypan_two_case_dataset_v1"
  "microwave_two_case_samples_v1"
  "tomato_cup_multitask_dataset_v1"
)

echo "[1/5] prepare staging dir: ${STAGING_DIR}"
rm -rf "${STAGING_DIR}"
mkdir -p "${STAGING_DIR}"

echo "[2/5] copy only .hdf5 from 7 task folders"
for d in "${TASK_DIRS[@]}"; do
  src="${ROOT_DIR}/${d}"
  dst="${STAGING_DIR}/${d}"
  if [[ ! -d "${src}" ]]; then
    echo "ERROR: missing folder: ${src}" >&2
    exit 1
  fi
  mkdir -p "${dst}"
  rsync -a \
    --include='*/' \
    --include='*.hdf5' \
    --exclude='*' \
    "${src}/" "${dst}/"
done

echo "[3/5] hdf5 counts"
total=0
for d in "${TASK_DIRS[@]}"; do
  c=$(find "${STAGING_DIR}/${d}" -type f -name '*.hdf5' | wc -l)
  total=$((total + c))
  echo "  ${d}: ${c}"
done
echo "  TOTAL: ${total}"

python - <<'PY'
import os
from pathlib import Path
from huggingface_hub import HfApi

token = os.environ.get("HF_TOKEN", "").strip()
if not token:
    raise SystemExit("ERROR: HF_TOKEN is required (password auth is not supported by Hugging Face).")

repo_name = os.environ.get("HF_REPO_NAME", "envtrap-7tasks-hdf5-v1")
staging_dir = os.environ.get("STAGING_DIR", "/data/LFT-W01_data/lhs_data/ObjectAppearanceMod_repo/.tmp_hf_upload_7tasks")

api = HfApi(token=token)
who = api.whoami()
namespace = who["name"]
repo_id = f"{namespace}/{repo_name}"

print(f"[4/5] create/get dataset repo: {repo_id}")
api.create_repo(repo_id=repo_id, repo_type="dataset", private=True, exist_ok=True)

print("[5/5] upload folder (hdf5 only)")
api.upload_folder(
    folder_path=staging_dir,
    repo_id=repo_id,
    repo_type="dataset",
    ignore_patterns=["*.png", "*.jpg", "*.jpeg", "*.webp", "*.mp4", "*.avi", "*.mov", "*.mkv", "*.json", "*.md", "*.txt"],
    commit_message="Upload 7 task folders (HDF5 only)",
)

print("DONE")
print(f"repo: https://huggingface.co/datasets/{repo_id}")
PY

