#!/usr/bin/env bash
# Copy the workspace between this PC and Google Drive with rclone (https://rclone.org).
#
# Once: `rclone config` -> new remote, name "gdrive", type "drive" (Google Drive), sign in.
#
#   bash setup/drive_sync.sh pull   # Drive -> this PC (before working here)
#   bash setup/drive_sync.sh push   # this PC -> Drive (after each stage / at the end)
#   bash setup/drive_sync.sh finish # at the very end: copy EVERYTHING (except caches) to
#                                   # Drive, then verify every file arrived intact. Only
#                                   # after "all files verified" is it safe to delete the
#                                   # workspace on this PC.
#   bash setup/drive_sync.sh push-results
#                                   # only what a run's results need (~0.3 GB per run
#                                   # instead of ~3.5 GB): tables, figures, trained
#                                   # adapters, per-image scores, selections. The big
#                                   # re-creatable files (CLIP targets, predictions,
#                                   # full-size reconstructions) stay on this PC only.
#
# Always `copy`, never `sync`: it only adds and updates files and never deletes anything
# on either side. Caches (re-downloadable) are skipped. Files still being written are
# skipped by size/time checks on the next run. Options:
#   DRIVE_REMOTE=gdrive:mindeye2_lora   where on Drive (default: My Drive/mindeye2_lora)
set -euo pipefail

: "${MINDEYE_LORA_ROOT:?set MINDEYE_LORA_ROOT to your workspace folder first}"
REMOTE="${DRIVE_REMOTE:-gdrive:mindeye2_lora}"
command -v rclone >/dev/null || { echo "✗ rclone not installed: https://rclone.org/install/"; exit 1; }

FLAGS=(--exclude "cache/**" --exclude "*.tmp" --exclude "*.tmp.npy" --exclude "*.tmp.npz"
       --transfers 8 --checkers 16 --drive-chunk-size 64M --progress)
RESULTS=(--include "results/**" --include "MANIFEST.json"
         --include "runs/*/adapter.pt" --include "runs/*/result.json" --include "runs/*/*.json"
         --include "runs/*/per_sample_metrics.npz" --include "runs/*/recon_metrics_*"
         --include "runs/*/recon_thumbs_*" --include "data/*_selection.json"
         --include "data/*_meta.json" --include "data/subj01_beta_scores.npz"
         --include "data/subj01_pool_scores_*"
         --transfers 8 --checkers 16 --drive-chunk-size 64M --progress)
case "${1:-}" in
  pull) rclone copy "${REMOTE}" "${MINDEYE_LORA_ROOT}" "${FLAGS[@]}" ;;
  push) rclone copy "${MINDEYE_LORA_ROOT}" "${REMOTE}" "${FLAGS[@]}" ;;
  push-results) rclone copy "${MINDEYE_LORA_ROOT}" "${REMOTE}" "${RESULTS[@]}" ;;
  finish)
    rclone copy "${MINDEYE_LORA_ROOT}" "${REMOTE}" "${FLAGS[@]}"
    echo "→ verifying (compares every file's size and checksum with Drive)"
    if rclone check "${MINDEYE_LORA_ROOT}" "${REMOTE}" --one-way --exclude "cache/**" \
         --exclude "*.tmp" --exclude "*.tmp.npy" --exclude "*.tmp.npz"; then
      echo "✔ all files verified on Google Drive (${REMOTE})."
      echo "  It is now safe to delete the workspace on this PC: rm -rf \"${MINDEYE_LORA_ROOT}\""
    else
      echo "✗ some files differ or are missing on Drive (listed above): run finish again."
      exit 1
    fi ;;
  size) echo "this PC:"; rclone size "${MINDEYE_LORA_ROOT}" --exclude "cache/**"
        echo "Drive:";   rclone size "${REMOTE}" --exclude "cache/**" ;;
  *) echo "usage: bash setup/drive_sync.sh pull|push|push-results|finish|size"; exit 1 ;;
esac
echo "✔ ${1} done"
