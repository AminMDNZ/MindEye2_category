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

KINDS = ("category",)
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
        return spec

    @property
    def tag(self) -> str:
        slug = re.sub(r"[^a-z0-9]+", "", self.category.lower())
        tag = (f"cat-{slug}-{self.rule}-{int(self.n_images)}-{self.viewing}"
               f"-s{int(self.selection_seed)}")
        if self.subset_of is not None:   # unchanged tags for the original design
            tag += f"-of{int(self.subset_of)}g{int(self.subset_index)}"
        return tag

    def describe(self) -> str:
        views = "all 3 viewings" if self.viewing == "all" else f"{self.viewing} viewing"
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


def select_category_trials(pool: TrialPool, table: ObjectTable, spec: TrainSetSpec,
                           subj: int = 1) -> tuple[np.ndarray, dict]:
    """Pick the images and the trial of each to train on.

    Returns an (n_images, 17) behav table in MindEye2's layout (only the columns the
    pipeline reads are filled; the rest are -1, MindEye2's "missing") and a record of
    exactly what was chosen.
    """
    k = category_index(table, spec.category)
    member = memberships(table)[spec.rule][:, k]
    candidates = pool.image_ids[member[pool.image_ids]]
    test_ids = pool.test_image_ids[member[pool.test_image_ids]]
    n = int(spec.n_images)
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

    if spec.viewing == "first":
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
        "n_candidates": int(len(candidates)),
        "n_selected": n,
        "n_trials": int(len(picks)),
        "trials_per_session": {int(s): int(c) for s, c in zip(sessions, per_session)},
        "test_images_in_category": int(len(test_ids)),
        "selected_image_ids": chosen.tolist(),
        "selected_global_trials": pool.global_trials[picks].tolist(),
        "category_test_image_ids": test_ids.tolist(),
    }
    return behav, info


def selection_path(ws, subj: int, tag: str):
    return ws["data"] / f"subj{subj:02d}_{tag}_selection.json"


def prepare_train_set(ws, subj: int, spec: TrainSetSpec) -> tuple[np.ndarray, dict]:
    """Build (or rebuild; it is deterministic and cheap) the training trials for `spec`."""
    table, _ = load_object_table(ws)
    pool, _ = prepare_trial_pool(ws, subj=subj)
    behav, info = select_category_trials(pool, table, spec, subj=subj)
    write_json(selection_path(ws, subj, spec.tag), info)
    log.info("training set %s: %s; %d candidates, %d test images in the category",
             spec.tag, spec.describe(), info["n_candidates"], info["test_images_in_category"])
    return behav, info
