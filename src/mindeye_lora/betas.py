"""Choosing training betas by the betas themselves (no model).

`cli score-betas` (CPU, ~10-20 min, ~6 GB RAM) reads every beta of every training image
seen 3 times (~27,000 betas of ~9,000 images), z-scores each voxel over all of them and
saves, per beta:

    reliability  correlation (over voxels) between the beta and the mean of the other two
                 betas of the same image: how much of it is the image's real response
                 rather than noise (higher = cleaner)
    features     the beta compressed to 256 numbers (principal components): where it lies
                 in "brain-response space", used to spread a selection out

Then a `betas` training set picks `n_images` betas, ALWAYS one per image (so every run
trains on n different images, as the other runs do):

    reliable  the most reliable beta of each image; the n images whose best beta is the
              most reliable
    diverse   "cover most": k-means splits the betas into n groups of similar responses
              and the beta nearest each group's centre is taken, so the selection covers
              the whole space without piling up in dense regions (and, unlike picking the
              most distant points, without favouring outliers, which are mostly noise)
    reldiv    `diverse`, but only among betas at least as reliable as the median

The pool can be every training image or only one category (`within_category`). Torch-free.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .utils import log

N_COMPONENTS = 256
STRATEGIES = ("reliable", "diverse", "reldiv")


# --------------------------------------------------------------------------------------
# scores
# --------------------------------------------------------------------------------------
def beta_scores_path(ws, subj: int) -> Path:
    return ws["data"] / f"subj{subj:02d}_beta_scores.npz"


def reliability(x: np.ndarray) -> np.ndarray:
    """x: (n_images, 3, V) z-scored betas -> (n_images, 3): corr of each beta with the
    mean of the image's other two."""
    x = np.asarray(x, dtype=np.float32)
    total = x.sum(1, keepdims=True)
    others = (total - x) / (x.shape[1] - 1)
    a = x - x.mean(-1, keepdims=True)
    b = others - others.mean(-1, keepdims=True)
    num = (a * b).sum(-1)
    den = np.sqrt((a * a).sum(-1) * (b * b).sum(-1)) + 1e-12
    return (num / den).astype(np.float32)


def pca_features(x: np.ndarray, k: int = N_COMPONENTS, seed: int = 0,
                 n_iter: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Randomised PCA of the rows of x (n, V), columns already centred. Returns the
    (n, k) scores and the fraction of variance each component explains."""
    x = np.asarray(x, dtype=np.float32)
    k = min(int(k), min(x.shape) - 1)
    rng = np.random.default_rng(int(seed))
    q = x @ rng.standard_normal((x.shape[1], k + 10)).astype(np.float32)
    for _ in range(int(n_iter)):
        q, _ = np.linalg.qr(q)
        q = x @ (x.T @ q)
    q, _ = np.linalg.qr(q)
    _, s, vt = np.linalg.svd(q.T @ x, full_matrices=False)
    scores = (x @ vt[:k].T).astype(np.float32)
    total = sum(float(np.einsum("ij,ij->", x[i:i + 2048], x[i:i + 2048], dtype=np.float64))
                for i in range(0, len(x), 2048))
    return scores, (s[:k] ** 2 / max(total, 1e-12)).astype(np.float32)


def score_betas(ws, subj: int = 1, k: int = N_COMPONENTS, force: bool = False) -> Path:
    from .active import _local_dir, image_trials, read_rows, scorable_images
    from .assets import BETAS_TPL, hf_download
    from .trials import prepare_trial_pool

    out = beta_scores_path(ws, subj)
    if out.exists() and not force and load_beta_scores(out) is not None:
        log.info("beta scores already computed: %s", out.name)
        return out
    pool, _ = prepare_trial_pool(ws, subj=subj)
    ids = scorable_images(pool)
    trials = image_trials(pool, ids)                                   # (n, 3)
    betas_file = hf_download(BETAS_TPL.format(subj=subj), _local_dir(ws))
    log.info("reading %d betas of %d images", trials.size, len(ids))
    x = read_rows(betas_file, trials.ravel())                          # (3n, V)
    mu = x.mean(0, keepdims=True)
    sd = x.std(0, keepdims=True) + 1e-6
    x -= mu
    x /= sd
    x3 = x.reshape(len(ids), 3, -1)
    rel = np.concatenate([reliability(x3[i:i + 500]) for i in range(0, len(ids), 500)])
    log.info("reliability: median %.3f (5%%-95%%: %.3f-%.3f)", float(np.median(rel)),
             *np.percentile(rel, [5, 95]))
    log.info("compressing to %d components (randomised PCA)", k)
    feats, var = pca_features(x, k)
    del x, x3
    tmp = out.with_name(out.stem + ".tmp.npz")
    np.savez(tmp, image_ids=ids, global_trials=trials, reliability=rel,
             features=feats.reshape(len(ids), 3, -1).astype(np.float16), explained=var)
    tmp.replace(out)
    log.info("beta scores -> %s (%d components explain %.1f%% of the variance)",
             out.name, len(var), 100 * float(var.sum()))
    return out


def load_beta_scores(path: Path) -> dict | None:
    try:
        with np.load(path) as z:
            d = {k: z[k] for k in z.files}
    except Exception:
        return None
    need = {"image_ids", "global_trials", "reliability", "features"}
    return d if need <= set(d) else None


# --------------------------------------------------------------------------------------
# selection (one beta per image)
# --------------------------------------------------------------------------------------
def select_reliable(rel: np.ndarray, allowed_images: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """-> (image rows, view of each): the n images whose best beta is most reliable."""
    rel = np.asarray(rel)
    rows = np.flatnonzero(allowed_images)
    best_view = rel[rows].argmax(1)
    best = rel[rows, best_view]
    order = np.argsort(-best, kind="stable")[: int(n)]
    return rows[order], best_view[order]


def kmeans(x: np.ndarray, k: int, seed: int = 0, n_iter: int = 25) -> np.ndarray:
    """Plain k-means (k-means++ start). Returns the (k, d) centres."""
    x = np.asarray(x, dtype=np.float32)
    rng = np.random.default_rng(int(seed))
    sq = (x * x).sum(1)
    centres = [x[rng.integers(len(x))]]
    d2 = ((x - centres[0]) ** 2).sum(1)
    for _ in range(1, int(k)):
        p = d2 / d2.sum() if d2.sum() > 0 else None
        c = x[rng.choice(len(x), p=p)]
        centres.append(c)
        d2 = np.minimum(d2, ((x - c) ** 2).sum(1))
    c = np.stack(centres)
    for _ in range(int(n_iter)):
        lab = (sq[:, None] - 2 * x @ c.T + (c * c).sum(1)[None]).argmin(1)
        new = np.zeros_like(c)
        cnt = np.bincount(lab, minlength=len(c))
        np.add.at(new, lab, x)
        empty = cnt == 0
        new[~empty] /= cnt[~empty, None]
        if empty.any():   # restart empty groups at the points farthest from their centre
            far = ((x - c[lab]) ** 2).sum(1).argsort()[::-1][: int(empty.sum())]
            new[empty] = x[far]
        if np.allclose(new, c, atol=1e-5):
            c = new
            break
        c = new
    return c


def select_diverse(features: np.ndarray, allowed: np.ndarray, n: int,
                   seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """features (n_images, 3, d); allowed (n_images, 3) bool. -> (image rows, view):
    the beta nearest each of n k-means centres, never two betas of one image."""
    feats = np.asarray(features, dtype=np.float32)
    img, view = np.nonzero(allowed)
    pts = feats[img, view]
    if len(np.unique(img)) < n:
        raise ValueError(f"only {len(np.unique(img))} images available; need {n}")
    centres = kmeans(pts, n, seed)
    d = ((pts[:, None, :] - centres[None]) ** 2).sum(-1) if len(pts) * n < 4e6 else (
        (pts * pts).sum(1)[:, None] - 2 * pts @ centres.T + (centres * centres).sum(1)[None])
    used_img: set[int] = set()
    out_rows, out_views = [], []
    # Centres in order of how close their best beta is, so tight groups are served first;
    # each takes its nearest beta whose image is still unused.
    order = np.argsort(d.min(0))
    by_dist = np.argsort(d, axis=0)
    for c in order:
        for p in by_dist[:, c]:
            if int(img[p]) not in used_img:
                used_img.add(int(img[p]))
                out_rows.append(int(img[p]))
                out_views.append(int(view[p]))
                break
    return np.array(out_rows, dtype=np.int64), np.array(out_views, dtype=np.int64)


def reldiv_threshold(rel: np.ndarray, allowed_images: np.ndarray, n: int) -> tuple[float, bool]:
    """Reliability cut for 'reldiv': the median of the pool's betas, lowered only as far
    as needed for at least n images to keep a beta (a small pool, e.g. 969 animal images
    for 700, would otherwise leave too few). -> (threshold, lowered?)."""
    rel = np.asarray(rel)
    med = float(np.median(rel[allowed_images]))
    best = np.sort(rel[allowed_images].max(1))[::-1]      # each image's best beta
    if int((best >= med).sum()) >= n:
        return med, False
    return float(best[int(n) - 1]), True


def select_betas(scores: dict, strategy: str, allowed_images: np.ndarray, n: int,
                 seed: int = 0) -> tuple[np.ndarray, np.ndarray, dict]:
    """-> (coco ids, global trial of the chosen beta of each, info)."""
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {STRATEGIES}")
    rel = scores["reliability"]
    allowed_images = np.asarray(allowed_images, dtype=bool)
    if int(allowed_images.sum()) < n:
        raise ValueError(f"only {int(allowed_images.sum())} images in the pool; need {n}")
    if strategy == "reliable":
        rows, views = select_reliable(rel, allowed_images, n)
    else:
        allowed = np.repeat(allowed_images[:, None], rel.shape[1], 1)
        threshold = None
        if strategy == "reldiv":
            threshold, relaxed = reldiv_threshold(rel, allowed_images, n)
            allowed &= rel >= threshold
        rows, views = select_diverse(scores["features"], allowed, n, seed)
    ids = scores["image_ids"][rows].astype(np.int64)
    gtr = scores["global_trials"][rows, views].astype(np.int64)
    chosen_rel = rel[rows, views]
    info = {"beta_reliability_selected_median": float(np.median(chosen_rel)),
            "beta_reliability_pool_median": float(np.median(rel[allowed_images])),
            "views_chosen": {int(v) + 1: int((views == v).sum()) for v in range(rel.shape[1])}}
    if strategy == "reldiv":
        info["reldiv_threshold"] = float(threshold)
        info["reldiv_threshold_relaxed"] = bool(relaxed)
        if relaxed:
            log.info("reldiv: the median reliability leaves fewer than %d images; threshold "
                     "lowered to %.4f so exactly enough images keep a beta", n, threshold)
    order = np.argsort(ids)
    return ids[order], gtr[order], info
