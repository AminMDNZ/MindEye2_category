"""Active learning: pick training images by how badly an existing model decodes them.

The scorer is a model that is already fine-tuned (by default the session-1 LoRA run,
`subj01_1sess_lora_r16_seed0`). `score-pool` runs it over every training image of the
subject (~9,000 images, each seen 3 times; the 3 betas are averaged, as for test images,
so a score reflects what the model does not know rather than one noisy trial) and
records, per image:

    rank_pct  where the true image ranks among ~1,000 images of its chunk when the
              model's prediction is compared with all their CLIP targets
              (1 = ranked first, 0 = ranked last)
    cos       cosine between the prediction and the true image's CLIP target

The `active` training set (trainsets.py) then takes the `n_images` images with the
lowest rank_pct (ties: lowest cos) and trains a fresh model on their first viewing,
exactly like every other run. `strategy: random` draws from the same pool instead:
the control that shows whether choosing helped at all.

Nothing large is stored: CLIP targets for 9,000 images (7.7 GB) are computed chunk by
chunk on the GPU and thrown away; only the two scores per image are kept (a few hundred
KB), and the work is saved after every chunk, so a disconnect loses at most one chunk.

The numpy parts (pool, ranks, selection, files) are torch-free and tested anywhere.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .trials import TrialPool
from .utils import log

N_VIEWINGS = 3
DEFAULT_CHUNK = 1000
COCO_FULL_GB = 23            # coco_images_224_float16.hdf5 (all 73k images)
BETAS_FULL_GB = 2


# --------------------------------------------------------------------------------------
# pool, ranks, selection (no torch)
# --------------------------------------------------------------------------------------
def scorable_images(pool: TrialPool) -> np.ndarray:
    """Training images seen exactly 3 times (averaging needs all three)."""
    return np.sort(pool.images_with(N_VIEWINGS)).astype(np.int64)


def image_trials(pool: TrialPool, ids: np.ndarray) -> np.ndarray:
    """(len(ids), 3) global trial numbers (= rows of the betas file) of each image."""
    return np.stack([pool.global_trials[pool.trials_of(int(i))] for i in ids]).astype(np.int64)


def chunks(ids: np.ndarray, size: int, seed: int) -> list[np.ndarray]:
    """Shuffle, then split into near-equal chunks of about `size` (none much smaller,
    so every image competes with a similar number of others)."""
    order = np.random.default_rng(int(seed)).permutation(np.asarray(ids, dtype=np.int64))
    n_chunks = max(1, int(round(len(order) / max(1, int(size)))))
    return [c for c in np.array_split(order, n_chunks) if len(c)]


def rank_percentiles(sims: np.ndarray) -> np.ndarray:
    """sims[i, j] = similarity of prediction i with target j. 1 = true target ranked
    first among all, 0 = ranked last."""
    sims = np.asarray(sims, dtype=np.float64)
    k = len(sims)
    if k < 2:
        return np.ones(k)
    true = np.diag(sims)
    better = (sims > true[:, None]).sum(1)
    return 1.0 - better / (k - 1)


def hardest(ids: np.ndarray, rank_pct: np.ndarray, cos: np.ndarray, n: int) -> np.ndarray:
    """The `n` images decoded worst: lowest rank_pct, ties broken by lowest cos."""
    order = np.lexsort((np.asarray(cos), np.asarray(rank_pct)))
    return np.sort(np.asarray(ids, dtype=np.int64)[order[: int(n)]])


def scores_path(ws, subj: int, scorer: str, n_max: int | None = None) -> Path:
    suffix = f"-n{int(n_max)}" if n_max else ""
    return ws["data"] / f"subj{subj:02d}_pool_scores_{scorer}{suffix}.npz"


def save_scores(path: Path, ids, rank_pct, cos, chunk_sizes, scorer_run: str,
                done_chunks: int, total_chunks: int) -> None:
    """Atomic: written to a temporary file, then renamed (a cut-off upload never
    replaces a good file)."""
    path = Path(path)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, image_ids=np.asarray(ids, dtype=np.int64),
             rank_pct=np.asarray(rank_pct, dtype=np.float32),
             cos=np.asarray(cos, dtype=np.float32),
             chunk_sizes=np.asarray(chunk_sizes, dtype=np.int64),
             scorer_run=np.array(scorer_run), done_chunks=np.array(int(done_chunks)),
             total_chunks=np.array(int(total_chunks)))
    tmp.replace(path)


def load_scores(path: Path) -> dict | None:
    """The saved scores, or None if missing/unreadable."""
    try:
        with np.load(path) as z:
            d = {k: z[k] for k in z.files}
    except Exception:
        return None
    d["scorer_run"] = str(d["scorer_run"])
    d["done_chunks"], d["total_chunks"] = int(d["done_chunks"]), int(d["total_chunks"])
    d["complete"] = d["done_chunks"] >= d["total_chunks"]
    return d


def scores_for(ws, subj: int, scorer: str, candidates: np.ndarray) -> dict:
    """Complete scores covering every candidate image, or a clear error."""
    path = scores_path(ws, subj, scorer)
    d = load_scores(path)
    if d is None or not d["complete"]:
        raise FileNotFoundError(
            f"No complete pool scores from the {scorer!r} model ({path.name}). Run "
            f"`score-pool` with this config first (GPU, ~45-60 min; it resumes).")
    missing = np.setdiff1d(candidates, d["image_ids"])
    if len(missing):
        raise ValueError(f"{path.name} lacks {len(missing)} of the candidate images "
                         f"(e.g. {int(missing[0])}); run `score-pool --force`.")
    return d


# --------------------------------------------------------------------------------------
# scoring (GPU)
# --------------------------------------------------------------------------------------
def _local_dir(ws) -> Path:
    """Where the full betas (2 GB) and image (23 GB) files go: never Google Drive.
    MINDEYE_LORA_CACHE if set (local PC), Colab's local disk on Colab, else the
    workspace's assets folder (a local workspace)."""
    import os

    from .env import in_colab

    if os.environ.get("MINDEYE_LORA_CACHE"):
        return Path(os.environ["MINDEYE_LORA_CACHE"]) / "hf_files"
    return Path("/content/mindeye_cache/hf") if in_colab() else Path(ws["assets"])


def _free_gb(path: Path) -> float:
    import shutil

    path.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(path).free / 1e9


def _session_stats(ws, cfg_scorer) -> tuple[np.ndarray, np.ndarray]:
    """The scorer's voxel z-scoring: mean/std of ITS training voxels, as at predict."""
    from .assets import AssetPaths, load_asset_meta
    from .data import build_subsets, normalise_voxels

    meta = load_asset_meta(ws, cfg_scorer.subj, cfg_scorer.data_tag)
    paths = AssetPaths(**{k: Path(v) for k, v in meta["files"].items()})   # as `predict`
    train, test, _ = build_subsets(paths, True)
    stats = normalise_voxels(train, test)
    return stats["mean"].astype(np.float32), stats["std"].astype(np.float32)


def score_pool(ws, cfg, scorer: str = "1sess", seed: int = 0, chunk: int = DEFAULT_CHUNK,
               max_images: int | None = None, remote_images: bool = False,
               batch: int = 16, force: bool = False, device: str = "cuda") -> Path:
    """Score every 3x-seen training image with the `scorer` run's model (see top)."""
    import dataclasses

    import torch

    from .assets import BETAS_TPL, COCO_IMAGES, RemoteH5, hf_download, local_h5_take  # noqa: F401
    from .embeddings import CLIPTokenEmbedder
    from .lora import load_adapter_state_dict
    from .train import build_arm_model, release_cuda
    from .cli import safe_torch_load
    from .trials import prepare_trial_pool
    from .utils import eta_string

    subj = cfg.subj
    arm = cfg.arms[0]
    cfg_scorer = dataclasses.replace(cfg, train_set=None)
    if cfg_scorer.data_tag != scorer:
        raise ValueError(f"scorer {scorer!r}: only the session-based run "
                         f"({cfg_scorer.data_tag}) is supported as a scorer for now")
    run_name = f"subj{subj:02d}_{scorer}_{arm.name}_seed0"
    weights = ws["runs"] / run_name / ("weights_full.pt" if arm.mode == "full" else "adapter.pt")
    if not weights.exists():
        raise FileNotFoundError(f"scorer weights not found: {weights}")

    pool, _ = prepare_trial_pool(ws, subj=subj)
    ids = scorable_images(pool)
    if max_images:
        ids = np.sort(np.random.default_rng(int(seed) + 7).choice(
            ids, size=min(int(max_images), len(ids)), replace=False))
        remote_images = True        # a quick test should not download 23 GB
    out_path = scores_path(ws, subj, scorer, max_images)
    parts = chunks(ids, chunk, seed)
    n = len(ids)

    # -- resume ----------------------------------------------------------------------
    pos = {int(i): k for k, i in enumerate(ids)}
    rank_pct = np.full(n, np.nan, dtype=np.float32)
    cos = np.full(n, np.nan, dtype=np.float32)
    start = 0
    prev = None if force else load_scores(out_path)
    if prev is not None and np.array_equal(prev["image_ids"], ids) \
            and prev["scorer_run"] == run_name \
            and list(prev["chunk_sizes"]) == [len(p) for p in parts]:
        if prev["complete"]:
            log.info("pool scores already complete: %s", out_path.name)
            return out_path
        start = prev["done_chunks"]
        rank_pct[:], cos[:] = prev["rank_pct"], prev["cos"]
        log.info("resuming pool scoring at chunk %d/%d", start + 1, len(parts))

    # -- data ------------------------------------------------------------------------
    local = _local_dir(ws)
    betas_file = hf_download(BETAS_TPL.format(subj=subj), local)
    coco_file = None
    if not remote_images:
        free = _free_gb(local)
        if Path(local / COCO_IMAGES).exists() or free > COCO_FULL_GB + 5:
            coco_file = hf_download(COCO_IMAGES, local)
        else:
            log.warning("only %.0f GB free in %s; streaming images instead of "
                        "downloading the %d GB file (slower)", free, local, COCO_FULL_GB)
    mu, sd = _session_stats(ws, cfg_scorer)
    trials = image_trials(pool, ids)                                  # (n, 3)
    log.info("averaging the 3 betas of %d images (%d trials)", n, trials.size)
    voxels = averaged_rows(betas_file, trials)                        # (n, V)
    voxels = ((voxels - mu) / sd).astype(np.float32)

    # -- models ----------------------------------------------------------------------
    model, _ = build_arm_model(cfg_scorer, arm, voxels.shape[1], ws, device)
    payload = safe_torch_load(weights, map_location=device, weights_only=False)["state_dict"]
    if arm.mode == "full":
        model.load_state_dict(payload, strict=False)
    else:
        load_adapter_state_dict(model, payload)
    model.eval()
    embedder = CLIPTokenEmbedder(backend=cfg.clip_backend, device=device)
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16,
             "fp32": torch.float32}[cfg.precision]

    def images_of(chunk_ids: np.ndarray) -> np.ndarray:
        if coco_file is not None:
            return local_h5_take(coco_file, chunk_ids)
        with RemoteH5(COCO_IMAGES) as rh:
            return rh.take(chunk_ids)

    t0 = time.time()
    for c in range(start, len(parts)):
        cid = parts[c]
        rows = np.array([pos[int(i)] for i in cid])
        imgs = images_of(cid)
        preds, targets = [], []
        with torch.no_grad():
            for b in range(0, len(cid), batch):
                t = embedder(torch.from_numpy(np.asarray(imgs[b:b + batch], np.float32)))
                targets.append(torch.nn.functional.normalize(t.float().flatten(1), dim=-1).half())
                v = torch.from_numpy(voxels[rows[b:b + batch]]).to(device).unsqueeze(1)
                with torch.autocast("cuda", dtype=dtype, enabled=cfg.precision != "fp32"):
                    out = model.backbone(model.ridge(v, 0))
                cv = out[1] if isinstance(out, (tuple, list)) and len(out) > 1 else out
                preds.append(torch.nn.functional.normalize(cv.float().flatten(1), dim=-1).half())
            p, t = torch.cat(preds), torch.cat(targets)
            # fp16 inputs (unit vectors), fp32 result: ~1.7 GB less GPU memory than fp32
            sims = (p @ t.T).float().cpu().numpy()
        del preds, targets, p, t
        rank_pct[rows] = rank_percentiles(sims)
        cos[rows] = np.diag(sims)
        save_scores(out_path, ids, rank_pct, cos, [len(q) for q in parts], run_name,
                    c + 1, len(parts))
        log.info("chunk %d/%d (%d images): median rank %.3f · %s", c + 1, len(parts),
                 len(cid), float(np.median(rank_pct[rows])),
                 eta_string(c + 1 - start, len(parts) - start, time.time() - t0))
    del embedder
    release_cuda(model)
    log.info("pool scores -> %s", out_path)
    return out_path


def read_rows(h5_path: Path, rows: np.ndarray, block: int = 2048) -> np.ndarray:
    """Rows `rows` (any order, repeats allowed) of the HDF5 file's dataset, as float32,
    reading the file in contiguous blocks (h5py is very slow at picking thousands of
    scattered rows one by one)."""
    import h5py

    flat = np.asarray(rows, dtype=np.int64).ravel()
    with h5py.File(h5_path, "r") as f:
        key = next(k for k in f.keys() if isinstance(f[k], h5py.Dataset))
        ds = f[key]
        out = np.empty((len(flat), ds.shape[1]), dtype=np.float32)
        lo, hi = int(flat.min()), int(flat.max()) + 1
        for b in range(lo, hi, block):
            sel = np.flatnonzero((flat >= b) & (flat < b + block))
            if len(sel):
                data = ds[b:min(b + block, hi)]
                out[sel] = data[flat[sel] - b]
    return out


def averaged_rows(h5_path: Path, rows: np.ndarray, block: int = 2048) -> np.ndarray:
    """Mean over axis 1 of the HDF5 rows `rows` (n, k)."""
    rows = np.asarray(rows, dtype=np.int64)
    x = read_rows(h5_path, rows, block)
    return x.reshape(*rows.shape, -1).mean(1).astype(np.float32)


def summarise_scores(d: dict, n: int) -> str:
    rp = d["rank_pct"]
    hard = np.sort(rp)[: int(n)]
    return (f"{len(rp)} images scored by {d['scorer_run']} "
            f"({len(d['chunk_sizes'])} chunks of ~{int(np.mean(d['chunk_sizes']))}): "
            f"rank percentile median {np.median(rp):.3f}; the {int(n)} hardest "
            f"{hard.min():.3f}-{hard.max():.3f}")
