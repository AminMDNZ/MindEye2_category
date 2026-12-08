"""Smoke test of every experiment's training-set selection, on the real data, in minutes.

For each config, the training set is built exactly as `assets` builds it, but with only
`n` images (default 24) and without writing anything, then checked:

  * every chosen trial really showed the image it is listed with, and is a training
    trial of this subject (not a test trial, not a test image)
  * the right number of different images and of trials (1 or 3 per image)
  * the kind's own promise: images inside the category (`category`, `within_category`),
    the right category/other split (`mixed`), near-equal categories (`balanced`), the
    lowest-scored images (`active: hardest`), one beta per image (`betas`)

The whole training pipeline after selection (assets -> ... -> compare) is the same code
for every kind; `configs/smoke_betas.yaml` and `configs/smoke_repeats.yaml` run it end to
end on tiny sets. Torch-free.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np

EXPERIMENT_CONFIGS = (
    "category_animal", "category_animal_repeats_g0", "category_animal_repeats_g1", "balanced_688", "active_hard_688", "active_random_688",
    "betas_reliable_688", "betas_diverse_688", "betas_reldiv_688",
    "animal_betas_reliable_700", "animal_betas_diverse_700", "animal_betas_reldiv_700",
    "animal_hardest_700", "animal_mix75_700",
)


def shrink(spec, n: int | None):
    """The same spec with `n` images (a repeats group keeps its parent's 700).
    n=None keeps the real size (`smoke-select --full`)."""
    if n is None:
        return spec
    return dataclasses.replace(spec, n_images=int(n))


def check_selection(pool, table, spec, behav: np.ndarray, info: dict,
                    scores: dict | None = None) -> list[str]:
    """Problems found (empty = all good)."""
    from .categories import memberships
    from .trainsets import BALANCE_RULE, category_index

    bad = []
    ids = behav[:, 0].astype(np.int64)
    gtr = behav[:, 5].astype(np.int64)
    uniq = np.unique(ids)
    n = int(spec.n_images)
    per_image = 3 if spec.viewing == "all" and spec.kind in ("category", "balanced",
                                                               "active", "mixed") else 1
    if len(uniq) != n:
        bad.append(f"{len(uniq)} different images, expected {n}")
    if len(ids) != n * per_image:
        bad.append(f"{len(ids)} trials, expected {n * per_image}")
    if len(np.unique(gtr)) != len(gtr):
        bad.append("a trial is used twice")
    index = {int(g): i for i, g in enumerate(pool.global_trials)}
    missing = [int(g) for g in gtr if int(g) not in index]
    if missing:
        bad.append(f"{len(missing)} trials are not training trials of this subject")
    else:
        shown = pool.coco_ids[[index[int(g)] for g in gtr]]
        if not np.array_equal(shown, ids):
            bad.append("a trial is listed with an image it did not show")
    if np.isin(uniq, pool.test_image_ids).any():
        bad.append("a test image is in the training set")

    k = category_index(table, spec.category)
    member = memberships(table)[spec.rule][:, k]
    if spec.kind == "category" or getattr(spec, "within_category", False):
        if not member[uniq].all():
            bad.append(f"an image outside '{spec.category}' ({spec.rule})")
    if spec.kind == "mixed":
        want = round(n * float(spec.fraction))
        got = int(member[uniq].sum())
        contains = memberships(table)["contains"][:, k]
        if got != want:
            bad.append(f"{got} category images, expected {want}")
        if contains[uniq[~member[uniq]]].any():
            bad.append("an 'other' image contains the category")
    if spec.kind == "balanced":
        counts = memberships(table)[BALANCE_RULE][uniq].sum(0)
        nonzero = counts[counts > 0]
        if nonzero.max() - nonzero.min() > 1 and len(nonzero) == len(counts):
            bad.append(f"categories not balanced: {counts.tolist()}")
    if spec.kind == "active" and spec.strategy == "hardest" and scores is not None:
        pos = np.isin(scores["image_ids"], uniq)
        if pos.sum() == len(uniq):
            worst_out = scores["rank_pct"][~pos]
            if spec.within_category:
                worst_out = scores["rank_pct"][~pos & member[scores["image_ids"]]]
            if len(worst_out) and scores["rank_pct"][pos].max() > worst_out.min() + 1e-6:
                bad.append("an easier image was chosen over a harder one")
        else:
            bad.append("chosen images missing from the scores")
    return bad


def smoke_select(ws, config_paths, n: int = 24, pool_scores: dict | None = None,
                 subj: int = 1) -> list[tuple[str, str, list[str], str]]:
    """-> [(config, tag, problems, summary)]. Nothing is written."""
    from .betas import beta_scores_path, load_beta_scores
    from .categories import load_object_table
    from .config import load_config
    from .trainsets import TrainSetSpec, select_category_trials
    from .trials import prepare_trial_pool

    table, _ = load_object_table(ws)
    pool, _ = prepare_trial_pool(ws, subj=subj)
    beta_scores = load_beta_scores(beta_scores_path(ws, subj))
    results = []
    for path in config_paths:
        name = Path(path).stem
        cfg = load_config(path)
        spec = shrink(TrainSetSpec.from_dict(cfg.train_set), n)
        scores = (beta_scores if spec.kind == "betas"
                  else pool_scores if spec.kind == "active" and spec.strategy == "hardest"
                  else None)
        if (n is None and spec.kind == "active" and spec.strategy == "hardest"
                and (scores is None or not scores.get("complete", False))):
            # full size needs the full score-pool; the queue computes it first
            results.append((name, spec.tag, [], "skipped: needs the full score-pool "
                                                 "(computed by this run's prepare step)"))
            continue
        if spec.kind == "active" and spec.strategy == "hardest" and scores is not None:
            # a quick-test score file covers only some images: choose among those
            keep = np.isin(pool.image_ids, scores["image_ids"])
            sub = _subpool(pool, pool.image_ids[keep])
        else:
            sub = pool
        try:
            behav, info = select_category_trials(sub, table, spec, subj=subj, scores=scores)
        except Exception as exc:    # report and carry on with the other configs
            results.append((name, spec.tag, [f"{type(exc).__name__}: {exc}"], ""))
            continue
        problems = check_selection(sub, table, spec, behav, info, scores)
        summary = (f"{len(np.unique(behav[:, 0]))} images, {len(behav)} trials, "
                   f"{len(info.get('trials_per_session', {}))} sessions")
        if "images_per_category" in info:
            top = sorted(info["images_per_category"].items(), key=lambda kv: -kv[1])[:3]
            summary += "; " + ", ".join(f"{k} {v}" for k, v in top if v)
        results.append((name, spec.tag, problems, summary))
    return results


def _subpool(pool, keep_ids: np.ndarray):
    """The trial pool restricted to some images (same arrays, fewer images)."""
    from .trials import TrialPool

    keep_ids = np.sort(np.asarray(keep_ids, dtype=np.int64))
    i = np.searchsorted(pool.image_ids, keep_ids)
    rows = np.concatenate([np.arange(pool.image_offsets[j],
                                     pool.image_offsets[j] + pool.image_counts[j]) for j in i])
    counts = pool.image_counts[i]
    offsets = np.concatenate([[0], np.cumsum(counts)[:-1]])
    return TrialPool(coco_ids=pool.coco_ids[rows], shards=pool.shards[rows],
                     sessions=pool.sessions[rows], global_trials=pool.global_trials[rows],
                     image_ids=keep_ids, image_counts=counts, image_offsets=offsets,
                     test_image_ids=pool.test_image_ids)


def format_smoke(results) -> str:
    lines = ["selection smoke test (nothing written):", ""]
    for name, tag, problems, summary in results:
        lines.append(f"  {'OK  ' if not problems else 'FAIL'}  {name:28s} {tag}")
        if summary:
            lines.append(f"        {summary}")
        for p in problems:
            lines.append(f"        -> {p}")
    fails = sum(bool(p) for _, _, p, _ in results)
    lines += ["", f"  {len(results) - fails}/{len(results)} OK"
              + (f" · {fails} FAILED" if fails else "")]
    return "\n".join(lines)
