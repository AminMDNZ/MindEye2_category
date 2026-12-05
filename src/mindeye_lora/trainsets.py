"""Which trials to fine-tune on, when it is not simply "the first N sessions".

The main experiment trains on session 1's 688 trials. The category experiment instead
trains on `n_images` *different* images of one COCO category, drawn from every session
the subject completed, each used once. Everything downstream (assets, embeddings,
training, prediction, evaluation) is unchanged; it simply receives a different list of
trials. This module builds that list.

A training set is described by a small dict in the config:

    train_set:
      kind: category
      category: animal     # a COCO supercategory, see `cli categories`
      rule: only           # dominant | contains | only (see categories.py)
      n_images: 700        # different images, one trial each
      viewing: first       # use the subject's first viewing of each image
      selection_seed: 0    # which images, when more are available than needed

and gets a short tag (e.g. `cat-animal-only-700-first-s0`) that names its data files and
runs, so it never collides with the session-based runs (`1sess`).

Choices, and why:

* **Images are sampled at random** (fixed `selection_seed`) from all eligible ones,
  rather than taking the earliest: the earliest would also be the ones nearest session 1
  in time, mixing "category" with "when scanned".
* **First viewing.** Session 1's trials are almost all first viewings, so using first
  viewings here keeps the comparison with the session-1 baseline about the category,
  not about familiarity with the image.

**Balanced** (`kind: balanced`): `n_images` different images spread as evenly as
possible over all 12 COCO supercategories, each image counted under its dominant
(largest-area) category, so every image belongs to exactly one group. A category with
too few images gives all it has and the rest is shared out among the others. Here
`category` and `rule` do not affect the selection; they only name the test images
reported separately (e.g. the 179 animal-only ones), so the run lines up with the
category runs:

    train_set:
      kind: balanced
      category: animal     # test images reported separately, as in the animal runs
      rule: only
      n_images: 688        # = session 1's trial count
      viewing: first

**Betas** (`kind: betas`): one beta per image, chosen by the betas themselves (most
reliable, most diverse, or both; see betas.py), from all images or one category
(`within_category`). **Mixed** (`kind: mixed`): `fraction` of the images from one
category, the rest spread over the others.

**Active** (`kind: active`): `strategy: hardest` takes the `n_images` images an existing
model (`scorer`, by default the session-1 run) decodes worst, from the scores
`cli score-pool` saved (see active.py); `strategy: random` draws from the same pool, as
the control. First viewing of each, like the other kinds.

Torch-free, so the tests run anywhere.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

import numpy as np

from .assets import BEHAV_COCO_IDX, BEHAV_GLOBAL_TRIAL, BEHAV_SESSION, BEHAV_SUBJECT
from .categories import RULES, ObjectTable, load_object_table, memberships
from .trials import TrialPool, prepare_trial_pool
from .utils import log, write_json

KINDS = ("category", "balanced", "active", "betas", "mixed")
STRATEGIES = {"active": ("hardest", "random"), "betas": ("reliable", "diverse", "reldiv")}
BALANCE_RULE = "dominant"   # one category per image, so the groups do not overlap
VIEWINGS = ("first", "all")
N_BEHAV_COLS = 17


@dataclass(frozen=True)
class TrainSetSpec:
    kind: str = "category"
    category: str = "animal"
    rule: str = "only"
    n_images: int = 700
    viewing: str = "first"
    selection_seed: int = 0
    # Repeats design: draw the images from the `subset_of` images an earlier run of the
    # same category/rule/seed selected (e.g. 700), as group `subset_index` of disjoint
    # groups of `n_images`. None = draw from every eligible image (the original design).
    subset_of: int | None = None
    subset_index: int = 0
    # Active learning (kind "active"): which images an existing model decodes worst
    # (`hardest`), or a random draw from the same pool (`random`, the control). `scorer`
    # names the scoring run's data tag (its model scored the pool: `cli score-pool`).
    strategy: str = "hardest"
    scorer: str = "1sess"
    # kinds "active" and "betas": choose only among images of `category` (under `rule`)
    within_category: bool = False
    # kind "mixed": this fraction of the images from `category`, the rest spread over
    # the other categories (images without any `category` object)
    fraction: float = 0.75

    @classmethod
    def from_dict(cls, d: dict) -> "TrainSetSpec":
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"train_set: unknown keys {sorted(unknown)}; "
                             f"allowed: {sorted(cls.__dataclass_fields__)}")
        spec = cls(**d)
        if spec.kind not in KINDS:
            raise ValueError(f"train_set.kind must be one of {KINDS}, got {spec.kind!r}")
        if spec.rule not in RULES:
            raise ValueError(f"train_set.rule must be one of {RULES}, got {spec.rule!r}")
        if spec.viewing not in VIEWINGS:
            raise ValueError(f"train_set.viewing must be one of {VIEWINGS}, got {spec.viewing!r}")
        if int(spec.n_images) < 1:
            raise ValueError("train_set.n_images must be positive")
        if spec.subset_of is not None:
            n, of, k = int(spec.n_images), int(spec.subset_of), int(spec.subset_index)
            if k < 0 or (k + 1) * n > of:
                raise ValueError(
                    f"train_set: group {k} of {n} images needs {(k + 1) * n} of the "
                    f"subset_of={of} images; at most {of // n} disjoint groups fit")
        elif int(spec.subset_index) != 0:
            raise ValueError("train_set.subset_index needs subset_of")
        if spec.kind != "category" and spec.subset_of is not None:
            raise ValueError("train_set: subset_of is only for kind 'category'")
        if spec.kind == "betas" and "strategy" not in d:
            raise ValueError("train_set: kind 'betas' needs a strategy: "
                             f"{STRATEGIES['betas']}")
        if spec.kind in STRATEGIES and spec.strategy not in STRATEGIES[spec.kind]:
            raise ValueError(f"train_set.strategy for kind {spec.kind!r} must be one of "
                             f"{STRATEGIES[spec.kind]}, got {spec.strategy!r}")
        if spec.within_category and spec.kind not in ("active", "betas"):
            raise ValueError("train_set.within_category is only for kinds 'active' and 'betas'")
        if spec.kind == "mixed" and not 0 < float(spec.fraction) < 1:
            raise ValueError("train_set.fraction must be between 0 and 1")
        return spec

    @property
    def tag(self) -> str:
        if self.kind == "balanced":   # category/rule only name the reported test images
            return f"bal-{BALANCE_RULE}-{int(self.n_images)}-{self.viewing}-s{int(self.selection_seed)}"
        slug = re.sub(r"[^a-z0-9]+", "", self.category.lower())
        within = f"-in{slug}{self.rule}" if self.within_category else ""
        if self.kind == "active":
            return (f"al-{self.strategy}-{int(self.n_images)}-{self.viewing}-"
                    f"{re.sub(r'[^a-z0-9]+', '', self.scorer.lower())}-s{int(self.selection_seed)}"
                    + within)
        if self.kind == "betas":
            return f"bt-{self.strategy}-{int(self.n_images)}-s{int(self.selection_seed)}{within}"
        if self.kind == "mixed":
            return (f"mix-{slug}-{self.rule}-{round(100 * float(self.fraction))}-"
                    f"{int(self.n_images)}-{self.viewing}-s{int(self.selection_seed)}")
        slug = re.sub(r"[^a-z0-9]+", "", self.category.lower())
        tag = (f"cat-{slug}-{self.rule}-{int(self.n_images)}-{self.viewing}"
               f"-s{int(self.selection_seed)}")
        if self.subset_of is not None:   # unchanged tags for the original design
            tag += f"-of{int(self.subset_of)}g{int(self.subset_index)}"
        return tag

    def describe(self) -> str:
        views = "all 3 viewings" if self.viewing == "all" else f"{self.viewing} viewing"
        pool = (f"'{self.category}' ({self.rule}) images" if self.within_category
                else "images")
        if self.kind == "active":
            how = (f"the ones the {self.scorer} model decodes worst" if self.strategy == "hardest"
                   else f"picked at random from the ones the {self.scorer} model scored")
            return (f"{int(self.n_images)} different {pool}, {how} (active learning), "
                    f"{views} of each, from all sessions")
        if self.kind == "betas":
            how = {"reliable": "the most reliable beta of the images whose best beta is "
                               "most reliable",
                   "diverse": "one beta per group of similar brain responses (k-means), "
                              "covering the whole response space",
                   "reldiv": "as 'diverse', among the more reliable half of the betas"}
            return (f"{int(self.n_images)} different {pool}, one beta each: "
                    f"{how[self.strategy]}; from all sessions")
        if self.kind == "mixed":
            k = round(int(self.n_images) * float(self.fraction))
            return (f"{int(self.n_images)} different images: {k} '{self.category}' "
                    f"({self.rule}) + {int(self.n_images) - k} spread over the other "
                    f"categories, {views} of each, from all sessions")
        if self.kind == "balanced":
            return (f"{int(self.n_images)} different images, about equal numbers from each "
                    f"of the 12 categories (by {BALANCE_RULE} object), {views} of each, "
                    f"from all sessions")
        text = (f"{int(self.n_images)} different '{self.category}' images (rule: "
                f"{self.rule}), {views} of each, from all sessions")
        if self.subset_of is not None:
            text += (f"; group {int(self.subset_index)} of the {int(self.subset_of)} images "
                     f"of the {self.parent().tag} run")
        return text

    def parent(self) -> "TrainSetSpec":
        """The original-design run whose images this group is drawn from."""
        return TrainSetSpec(kind=self.kind, category=self.category, rule=self.rule,
                            n_images=int(self.subset_of or self.n_images), viewing="first",
                            selection_seed=self.selection_seed)


def category_index(table: ObjectTable, name: str) -> int:
    wanted = name.strip().lower()
    for k, n in enumerate(table.supercategory_names):
        if n.lower() == wanted:
            return k
    raise KeyError(f"No COCO supercategory {name!r}. Known: {table.supercategory_names}")


def balanced_quota(available: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Images per category: as equal as possible, never more than a category has.

    Equal shares; a category short of its share gives all it has and the shortfall is
    shared among the rest, repeatedly. The last few (n not divisible) go to categories
    picked at random, so no category is favoured by its position in the list."""
    available = np.asarray(available, dtype=np.int64)
    if available.sum() < n:
        raise ValueError(f"only {int(available.sum())} images in all categories; need {n}")
    quota = np.zeros_like(available)
    left = int(n)
    while left > 0:
        open_ = np.flatnonzero(quota < available)
        share = left // len(open_)
        if share == 0:
            for k in rng.permutation(open_)[:left]:
                quota[k] += 1
            break
        for k in open_:
            add = min(share, int(available[k] - quota[k]))
            quota[k] += add
            left -= add
    return quota


def _choose_balanced(pool: TrialPool, table: ObjectTable, spec: TrainSetSpec,
                     subj: int) -> tuple[np.ndarray, int, dict]:
    dominant = memberships(table)[BALANCE_RULE]                     # (N, 12), one per row
    groups = [pool.image_ids[dominant[pool.image_ids, k]]
              for k in range(len(table.supercategory_names))]
    n = int(spec.n_images)
    rng = np.random.default_rng(int(spec.selection_seed))
    try:
        quota = balanced_quota(np.array([len(g) for g in groups]), n, rng)
    except ValueError as exc:
        raise ValueError(f"subj{subj:02d}: {exc}") from None
    picked = [rng.choice(g, size=int(q), replace=False) for g, q in zip(groups, quota)]
    chosen = np.sort(np.concatenate(picked)).astype(np.int64)
    per_category = {name: int(q) for name, q in zip(table.supercategory_names, quota)}
    return chosen, int(sum(len(g) for g in groups)), per_category


def _choose_active(pool: TrialPool, spec: TrainSetSpec, scores: dict | None,
                   member: np.ndarray) -> tuple[np.ndarray, int, dict]:
    from .active import hardest, scorable_images

    candidates = scorable_images(pool)
    if spec.within_category:
        candidates = candidates[member[candidates]]
    n = int(spec.n_images)
    if len(candidates) < n:
        raise ValueError(f"only {len(candidates)} scorable images; need {n}")
    if spec.strategy == "random":
        rng = np.random.default_rng(int(spec.selection_seed))
        return np.sort(rng.choice(candidates, size=n, replace=False)), len(candidates), {}
    if scores is None:
        raise ValueError("strategy 'hardest' needs the pool scores (run `score-pool`)")
    keep = np.isin(scores["image_ids"], candidates)
    ids, rp, cs = scores["image_ids"][keep], scores["rank_pct"][keep], scores["cos"][keep]
    chosen = hardest(ids, rp, cs, n)
    sel = np.isin(ids, chosen)
    return chosen, len(candidates), {
        "scorer_run": scores["scorer_run"],
        "rank_pct_selected": [float(rp[sel].min()), float(rp[sel].max())],
        "rank_pct_pool_median": float(np.median(rp)),
    }


def select_category_trials(pool: TrialPool, table: ObjectTable, spec: TrainSetSpec,
                           subj: int = 1, scores: dict | None = None) -> tuple[np.ndarray, dict]:
    """Pick the images and the trial of each to train on.

    Returns an (n_trials, 17) behav table in MindEye2's layout (only the columns the
    pipeline reads are filled; the rest are -1, MindEye2's "missing") and a record of
    exactly what was chosen. Handles both kinds ("category" and "balanced").
    """
    k = category_index(table, spec.category)
    member = memberships(table)[spec.rule][:, k]
    test_ids = pool.test_image_ids[member[pool.test_image_ids]]
    n = int(spec.n_images)
    if spec.kind == "balanced":
        chosen, n_candidates, per_category = _choose_balanced(pool, table, spec, subj)
        return _trials_for(pool, spec, chosen, test_ids, n_candidates, subj,
                           {"images_per_category": per_category})
    per_cat = lambda ids: {name: int(memberships(table)[BALANCE_RULE][ids][:, j].sum())  # noqa: E731
                           for j, name in enumerate(table.supercategory_names)}
    if spec.kind == "active":
        chosen, n_candidates, extra = _choose_active(pool, spec, scores, member)
        extra["images_per_category"] = per_cat(chosen)
        return _trials_for(pool, spec, chosen, test_ids, n_candidates, subj, extra)
    if spec.kind == "betas":
        from .betas import select_betas

        if scores is None:
            raise ValueError("kind 'betas' needs the beta scores (run `score-betas`)")
        allowed = (member[scores["image_ids"]] if spec.within_category
                   else np.ones(len(scores["image_ids"]), dtype=bool))
        allowed &= np.isin(scores["image_ids"], pool.image_ids)
        chosen, gtr, extra = select_betas(scores, spec.strategy, allowed, n,
                                          int(spec.selection_seed))
        extra["images_per_category"] = per_cat(chosen)
        index = {int(g): i for i, g in enumerate(pool.global_trials)}
        picks = np.array([index[int(g)] for g in gtr], dtype=np.int64)
        return _trials_for(pool, spec, chosen, test_ids, int(allowed.sum()), subj, extra,
                           picks=picks)
    if spec.kind == "mixed":
        chosen, n_candidates, extra = _choose_mixed(pool, table, spec, member, subj)
        extra["images_per_category"] = per_cat(chosen)
        return _trials_for(pool, spec, chosen, test_ids, n_candidates, subj, extra)
    candidates = pool.image_ids[member[pool.image_ids]]
    n_draw = int(spec.subset_of) if spec.subset_of is not None else n
    if len(candidates) < n_draw:
        raise ValueError(
            f"Only {len(candidates)} different '{spec.category}' images under rule "
            f"'{spec.rule}' for subj{subj:02d}; the training set needs {n_draw}."
        )
    # Exactly the draw the original design makes for `n_draw` images, so a repeats group
    # is guaranteed to come from the earlier run's images (tested).
    rng = np.random.default_rng(int(spec.selection_seed))
    chosen = np.sort(rng.choice(candidates, size=n_draw, replace=False))
    if spec.subset_of is not None:
        order = np.random.default_rng([int(spec.selection_seed), 1]).permutation(chosen)
        k = int(spec.subset_index)
        chosen = np.sort(order[k * n:(k + 1) * n])
    return _trials_for(pool, spec, chosen, test_ids, int(len(candidates)), subj, {})


def _choose_mixed(pool: TrialPool, table: ObjectTable, spec: TrainSetSpec,
                  member: np.ndarray, subj: int) -> tuple[np.ndarray, int, dict]:
    """`fraction` of the images from the category (random), the rest spread evenly over
    the other categories by dominant object, never an image containing the category."""
    k = category_index(table, spec.category)
    n = int(spec.n_images)
    n_cat = round(n * float(spec.fraction))
    rng = np.random.default_rng(int(spec.selection_seed))
    cat = pool.image_ids[member[pool.image_ids]]
    if len(cat) < n_cat:
        raise ValueError(f"only {len(cat)} '{spec.category}' images; need {n_cat}")
    chosen_cat = rng.choice(cat, size=n_cat, replace=False)
    contains = memberships(table)["contains"][:, k]
    dominant = memberships(table)[BALANCE_RULE]
    others = [pool.image_ids[dominant[pool.image_ids, j] & ~contains[pool.image_ids]]
              for j in range(len(table.supercategory_names)) if j != k]
    try:
        quota = balanced_quota(np.array([len(g) for g in others]), n - n_cat, rng)
    except ValueError as exc:
        raise ValueError(f"subj{subj:02d}: {exc}") from None
    rest = [rng.choice(g, size=int(q), replace=False) for g, q in zip(others, quota)]
    chosen = np.sort(np.concatenate([chosen_cat, *rest])).astype(np.int64)
    return chosen, int(len(cat) + sum(len(g) for g in others)), {
        "images_in_category": int(n_cat), "images_other": int(n - n_cat)}


def _trials_for(pool: TrialPool, spec: TrainSetSpec, chosen: np.ndarray,
                test_ids: np.ndarray, n_candidates: int, subj: int,
                extra: dict, picks: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    if picks is not None:     # the exact trial (beta) of each image was chosen already
        pass
    elif spec.viewing == "first":
        picks = np.array([pool.trials_of(int(c))[0] for c in chosen], dtype=np.int64)
    else:   # "all": every viewing of every image
        per = [pool.trials_of(int(c)) for c in chosen]
        short = [int(c) for c, t in zip(chosen, per) if len(t) < 3]
        if short:
            raise ValueError(f"{len(short)} chosen images were seen fewer than 3 times "
                             f"(e.g. {short[0]}); viewing 'all' expects 3 each")
        picks = np.concatenate(per).astype(np.int64)
    behav = np.full((len(picks), N_BEHAV_COLS), -1, dtype=np.float32)
    behav[:, BEHAV_COCO_IDX] = pool.coco_ids[picks]
    behav[:, BEHAV_SUBJECT] = subj
    behav[:, BEHAV_SESSION] = pool.sessions[picks]
    behav[:, BEHAV_GLOBAL_TRIAL] = pool.global_trials[picks]

    sessions, per_session = np.unique(pool.shards[picks] + 1, return_counts=True)
    info = {
        "spec": asdict(spec),
        "tag": spec.tag,
        "description": spec.describe(),
        "n_candidates": int(n_candidates),
        "n_selected": int(len(chosen)),
        "n_trials": int(len(picks)),
        "trials_per_session": {int(s): int(c) for s, c in zip(sessions, per_session)},
        "test_images_in_category": int(len(test_ids)),
        "selected_image_ids": chosen.tolist(),
        "selected_global_trials": pool.global_trials[picks].tolist(),
        "category_test_image_ids": test_ids.tolist(),
        **extra,
    }
    return behav, info


def selection_path(ws, subj: int, tag: str):
    return ws["data"] / f"subj{subj:02d}_{tag}_selection.json"


def prepare_train_set(ws, subj: int, spec: TrainSetSpec) -> tuple[np.ndarray, dict]:
    """Build (or rebuild; it is deterministic and cheap) the training trials for `spec`."""
    table, _ = load_object_table(ws)
    pool, _ = prepare_trial_pool(ws, subj=subj)
    scores = None
    if spec.kind == "active" and spec.strategy == "hardest":
        from .active import scorable_images, scores_for

        scores = scores_for(ws, subj, spec.scorer, scorable_images(pool))
    if spec.kind == "betas":
        from .betas import beta_scores_path, load_beta_scores

        scores = load_beta_scores(beta_scores_path(ws, subj))
        if scores is None:
            raise FileNotFoundError("No beta scores yet: run `score-betas` with this "
                                    "config first (CPU, ~10-20 min).")
    behav, info = select_category_trials(pool, table, spec, subj=subj, scores=scores)
    write_json(selection_path(ws, subj, spec.tag), info)
    log.info("training set %s: %s; %d candidates, %d test images in the category",
             spec.tag, spec.describe(), info["n_candidates"], info["test_images_in_category"])
    if "images_per_category" in info:
        log.info("images per category: %s", ", ".join(
            f"{k} {v}" for k, v in info["images_per_category"].items()))
    return behav, info
