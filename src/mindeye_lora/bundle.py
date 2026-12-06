"""Pack the results of every run into one zip, to move to another computer (USB, network)
and upload to Google Drive from there, without connecting this machine to Drive.

What goes in (a few GB): every table and figure (results/), and per run the trained
LoRA adapter, its result and settings files, the per-image scores, the image-metric
scores and thumbnails of the reconstructions; plus each training set's selection record
and the beta / pool scores. What stays out: re-creatable bulk (data arrays, CLIP targets,
predictions, full-size reconstructions, model caches). Torch-free.
"""
from __future__ import annotations

import fnmatch
import time
import zipfile
from pathlib import Path

INCLUDE = (
    "results/*", "MANIFEST.json",
    "runs/*/adapter.pt", "runs/*/weights_full.pt", "runs/*/*.json",
    "runs/*/per_sample_metrics.npz", "runs/*/recon_metrics_*", "runs/*/recon_thumbs_*",
    "data/*_selection.json", "data/*_meta.json", "data/subj*_beta_scores.npz",
    "data/subj*_pool_scores_*.npz",
)
EXCLUDE = ("*.tmp", "*.tmp.npy", "*.tmp.npz", "cache/*")


def wanted(rel: str) -> bool:
    return (any(fnmatch.fnmatch(rel, p) for p in INCLUDE)
            and not any(fnmatch.fnmatch(rel, p) for p in EXCLUDE))


def bundle_files(root: Path) -> list[Path]:
    root = Path(root)
    return sorted(p for p in root.rglob("*")
                  if p.is_file() and wanted(p.relative_to(root).as_posix()))


def make_bundle(root: Path, out: Path | None = None) -> Path:
    root = Path(root)
    out = Path(out) if out else root.parent / f"mindeye2_lora_results_{time.strftime('%Y%m%d_%H%M')}.zip"
    files = bundle_files(root)
    tmp = out.with_suffix(".zip.part")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for f in files:
            rel = f.relative_to(root).as_posix()
            # already-compressed formats: store, do not spend time recompressing
            ctype = zipfile.ZIP_STORED if f.suffix in (".pt", ".npz", ".png") else zipfile.ZIP_DEFLATED
            z.write(f, f"mindeye2_lora/{rel}", compress_type=ctype)
    with zipfile.ZipFile(tmp) as z:          # verify before calling it done
        bad = z.testzip()
        if bad:
            raise RuntimeError(f"bundle damaged at {bad}; run again")
        n = len(z.namelist())
    tmp.replace(out)
    return out, n
