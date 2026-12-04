"""Reuse CLIP targets another training set of the same subject already computed.

Every training set shares the 1,000 test images, and the repeats groups and the smoke
test only use images of the 700-image run, so their CLIP targets already exist. Copying
them skips loading the 10 GB bigG model (~15 min on a fresh Colab runtime).

Used only when EVERY image is found; otherwise `precompute` embeds everything as before.
Safety: for each donor, a few of its stored images are compared with ours (same NSD id
must mean the same pixels), so a mismatched or stale file is never reused. No torch.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .utils import human_bytes, log


def embedding_donors(data: Path, subj: int, exclude_tag: str) -> list[dict]:
    """Other training sets of `subj` with an image index, images and CLIP targets."""
    out = []
    pre = f"subj{subj:02d}_clip_"
    for emb in sorted(Path(data).glob(f"{pre}*.npy")):
        tag = emb.name[len(pre):-len(".npy")]
        if tag == exclude_tag or tag.endswith((".tmp", ".progress")):
            continue
        idx = Path(data) / f"subj{subj:02d}_coco_idx_{tag}.npy"
        img = Path(data) / f"subj{subj:02d}_images_{tag}.npy"
        if idx.exists() and img.exists():
            out.append({"tag": tag, "index": idx, "images": img, "emb": emb})
    return out


def reuse_embeddings(images_path: Path, index_path: Path, out_path: Path,
                     donors: list[dict], n_verify: int = 3) -> bool:
    """Write `out_path` from donors' rows if all images are covered. True if written."""
    images = np.load(images_path, mmap_mode="r")
    ids = np.load(index_path)
    n = len(ids)
    if len(images) != n:
        return False
    plan: list[tuple[dict, np.ndarray, np.ndarray]] = []   # donor, our rows, their rows
    found = np.zeros(n, dtype=bool)
    shape = None
    for d in donors:
        try:
            d_ids = np.load(d["index"])
            d_emb = np.load(d["emb"], mmap_mode="r")
            d_img = np.load(d["images"], mmap_mode="r")
        except Exception as exc:          # truncated / unreadable: skip this donor
            log.warning("not reusing CLIP targets of %s (%s)", d["tag"], exc)
            continue
        if not (len(d_ids) == len(d_emb) == len(d_img)) or d_img.shape[1:] != images.shape[1:]:
            continue
        if shape is not None and d_emb.shape[1:] != shape:
            continue
        pos = {int(x): i for i, x in enumerate(d_ids)}
        mine = np.array([j for j in np.flatnonzero(~found) if int(ids[j]) in pos],
                        dtype=np.int64)
        if not len(mine):
            continue
        theirs = np.array([pos[int(ids[j])] for j in mine], dtype=np.int64)
        step = max(1, len(mine) // n_verify)
        for j, k in zip(mine[::step][:n_verify], theirs[::step][:n_verify]):
            if not np.allclose(np.asarray(images[j], np.float32),
                               np.asarray(d_img[k], np.float32), atol=1e-3):
                log.warning("images of %s differ from ours; not reusing its CLIP targets",
                            d["tag"])
                break
        else:
            shape = d_emb.shape[1:]
            plan.append((d, mine, theirs))
            found[mine] = True
        if found.all():
            break
    if not found.all():
        if found.any():
            log.info("CLIP targets: only %d of %d images found in earlier training sets; "
                     "computing all", int(found.sum()), n)
        return False

    tmp = Path(out_path).with_suffix(".reuse.tmp.npy")
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(n, *shape))
    for d, mine, theirs in plan:
        d_emb = np.load(d["emb"], mmap_mode="r")
        order = np.argsort(theirs)
        for s in range(0, len(order), 64):                # bounded memory
            o = order[s:s + 64]
            out[mine[o]] = np.asarray(d_emb[theirs[o]], dtype=np.float16)
        log.info("CLIP targets: %d rows copied from %s", len(mine), d["tag"])
    out.flush()
    del out
    check = np.load(tmp, mmap_mode="r")
    if check.shape != (n, *shape):
        Path(tmp).unlink(missing_ok=True)
        return False
    del check
    Path(tmp).replace(out_path)
    log.info("wrote %s (%s) without recomputing", Path(out_path).name,
             human_bytes(Path(out_path).stat().st_size))
    return True
