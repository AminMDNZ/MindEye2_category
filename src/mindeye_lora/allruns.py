"""All runs side by side: reconstructions of fixed image sets and one comparison table.

Two fixed sets of test images, the same for every run:

    animal   n of the 179 animal-only test images (a fixed random subset; with n=179 or
             more, all of them). Same images as `recon-category --n_images n`.
    variety  n test images spread evenly over the 12 COCO categories (by dominant
             object), e.g. 2 per category for n=24

`recon-sets` decodes both sets for ONE run (SDXL unCLIP, ~30 s/image on a T4), reusing any
reconstructions already saved that contain the images, scores them with all 8 image
metrics (CLIP included, see below) and saves per run, per set:

    recon_metrics_<set>.npz   the metrics, per image
    recon_thumbs_<set>.npz    128 px copies, for the comparison figure

`compare-all` (CPU, minutes) then puts every finished run in one table: retrieval on the
animal / other / all test images (from each run's saved per-image scores) and the image
metrics on each set, each with its difference from the session-1 run and whether that
difference is significant (paired t-test, p < 0.05), plus one figure per set with every
run's reconstructions under the ground truth.

CLIP metric memory: the CLIP image metric used to be killed on Colab's 12.7 GB of RAM,
because full-size images (3 x 768 x 768) of both sets were held while the 2B-parameter
image tower loaded. The CLIP tower only ever sees 224 px images, so they are shrunk to
224 px first (the same resize the tower does itself) and the full-size copies freed.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .utils import log, write_json

# (number, short label, config). Run 0 is the published session-1 run.
RUNS = (
    (0, "session-1", "main"),
    (1, "animal 700x1", "category_animal"),
    (2, "animal g0 229x3", "category_animal_repeats_g0"),
    (3, "animal g1 229x3", "category_animal_repeats_g1"),
    (4, "balanced", "balanced_688"),
    (5, "active hardest", "active_hard_688"),
    (6, "active random", "active_random_688"),
    (7, "betas reliable", "betas_reliable_688"),
    (8, "betas diverse", "betas_diverse_688"),
    (9, "betas rel+div", "betas_reldiv_688"),
    (10, "animal reliable", "animal_betas_reliable_700"),
    (11, "animal diverse", "animal_betas_diverse_700"),
    (12, "animal rel+div", "animal_betas_reldiv_700"),
    (13, "animal hardest", "animal_hardest_700"),
    (14, "animal 3/4 mix", "animal_mix75_700"),
)
ARM = "lora_r16"
THUMB = 128


# --------------------------------------------------------------------------------------
# image sets (no torch)
# --------------------------------------------------------------------------------------
def animal_test_ids(table, test_ids: np.ndarray, category: str = "animal",
                    rule: str = "only") -> np.ndarray:
    from .categories import memberships
    from .trainsets import category_index

    member = memberships(table)[rule][:, category_index(table, category)]
    return np.sort(np.asarray(test_ids, dtype=np.int64)[member[test_ids]])


def animal_set(animal_ids: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    """Exactly the subset `recon-category --n_images n` uses (category_positions)."""
    wanted = np.sort(np.asarray(animal_ids, dtype=np.int64))
    if n is not None and n < len(wanted):
        wanted = np.sort(np.random.default_rng(seed).choice(wanted, size=n, replace=False))
    return wanted


def variety_set(table, test_ids: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    """n test images spread evenly over the categories (dominant object)."""
    from .categories import memberships
    from .trainsets import BALANCE_RULE, balanced_quota

    test_ids = np.sort(np.asarray(test_ids, dtype=np.int64))
    dominant = memberships(table)[BALANCE_RULE]
    groups = [test_ids[dominant[test_ids, k]] for k in range(dominant.shape[1])]
    rng = np.random.default_rng(seed)
    quota = balanced_quota(np.array([len(g) for g in groups]), int(n), rng)
    picks = [rng.choice(g, size=int(q), replace=False) for g, q in zip(groups, quota)]
    return np.sort(np.concatenate(picks)).astype(np.int64)


def set_names(n_animal: int, n_variety: int) -> dict[str, str]:
    return {"animal": f"animal-only-test-n{int(n_animal)}", "variety": f"variety-test-n{int(n_variety)}"}


def image_sets(ws, subj: int, n_animal: int, n_variety: int) -> dict[str, np.ndarray]:
    """{set file name: NSD ids}."""
    from .categories import load_object_table
    from .trials import prepare_trial_pool

    table, _ = load_object_table(ws)
    pool, _ = prepare_trial_pool(ws, subj=subj)
    names = set_names(n_animal, n_variety)
    return {names["animal"]: animal_set(animal_test_ids(table, pool.test_image_ids), n_animal),
            names["variety"]: variety_set(table, pool.test_image_ids, n_variety)}


# --------------------------------------------------------------------------------------
# runs
# --------------------------------------------------------------------------------------
def run_of(cfg, arm: str = ARM) -> tuple[str, str]:
    """(data tag, run name) of a config's run (seed 0)."""
    return cfg.data_tag, f"subj{cfg.subj:02d}_{cfg.data_tag}_{arm}_seed0"


def registered_runs(config_dir: str | Path = "configs", extra: list[str] | None = None):
    """[(number, label, config path)] for the 15 runs, plus any extra configs."""
    out = [(n, label, Path(config_dir) / f"{name}.yaml") for n, label, name in RUNS]
    for p in extra or []:
        path = Path(p if str(p).endswith(".yaml") else Path(config_dir) / f"{p}.yaml")
        out.append((None, path.stem, path))
    return out


def positions_for_ids(ws, subj: int, tag: str, run_dir: Path, ids: np.ndarray) -> np.ndarray:
    from .compare_category import nsd_ids_for_rows

    rows = np.load(run_dir / "predictions" / "rows.npy", mmap_mode="r")
    have = nsd_ids_for_rows(ws, subj, tag, np.asarray(rows))
    pos = {int(x): i for i, x in enumerate(have)}
    missing = [int(x) for x in ids if int(x) not in pos]
    if missing:
        raise ValueError(f"{len(missing)} test images missing from {run_dir.name}")
    return np.array([pos[int(x)] for x in ids], dtype=np.int64)


def to_thumbs(x) -> np.ndarray:
    """[N, 3, H, W] float in [0, 1] (numpy or torch) -> [N, THUMB, THUMB, 3] uint8."""
    import torch

    t = torch.as_tensor(np.asarray(x, dtype=np.float32))
    t = torch.nn.functional.interpolate(t, size=(THUMB, THUMB), mode="bilinear",
                                        align_corners=False, antialias=True)
    return (t.clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).numpy()


# --------------------------------------------------------------------------------------
# recon-sets (GPU)
# --------------------------------------------------------------------------------------
def shrink_for_clip(x, size: int = 224, batch: int = 16):
    """The CLIP tower's own resize (bicubic, antialiased), done ahead, in batches."""
    import torch

    out = []
    for s in range(0, len(x), batch):
        b = x[s:s + batch].float().clamp(0, 1)
        if b.shape[-1] != size:
            b = torch.nn.functional.interpolate(b, size=(size, size), mode="bicubic",
                                                align_corners=False, antialias=True)
        out.append(b)
    return torch.cat(out)


def score_recons(suite, recons, gt, have: dict, skip_clip: bool, save) -> dict:
    """Light metrics at full size, then CLIP at 224 px. `save(scores)` after each stage."""
    import gc

    light = ("pixcorr", "ssim", "alexnet2", "alexnet5", "inception", "effnet", "swav")
    scores = dict(have)
    todo = [m for m in light if m not in scores]
    if todo:
        scores.update(suite(recons.float(), gt.float(),
                            skip=tuple(m for m in light + ("clip",) if m not in todo)))
        save(scores)
    suite.release()
    if not skip_clip and "clip" not in scores:
        r224, g224 = shrink_for_clip(recons), shrink_for_clip(gt)
        gc.collect()
        scores.update(suite(r224, g224, skip=light, clamp=False))
        del r224, g224
        save(scores)
        suite.release()
    return scores


def recon_sets(ws, cfg, n_animal: int = 24, n_variety: int = 24, num_steps: int = 38,
               device: str = "cuda", skip_clip: bool = False, force: bool = False,
               arm: str = ARM) -> dict:
    """Decode and score both image sets for one run (see top)."""
    import gc

    import torch

    from .compare_category import load_metric_cache, nsd_ids_for_rows, save_metric_cache
    from .evaluate import ImageMetricSuite, PredictionStore
    from .recon import load_ground_truth, reconstruct_for_run

    tag, run_name = run_of(cfg, arm)
    run_dir = ws["runs"] / run_name
    if not PredictionStore.is_complete(run_dir / "predictions"):
        raise FileNotFoundError(f"predictions of {run_name} are missing or incomplete: run "
                                "`predict` for it first (it redoes damaged files)")
    sets = image_sets(ws, cfg.subj, n_animal, n_variety)
    cache = np.load(ws["data"] / f"subj{cfg.subj:02d}_coco_idx_{tag}.npy")
    row_of = {int(x): i for i, x in enumerate(cache)}
    images_file = ws["data"] / f"subj{cfg.subj:02d}_images_{tag}.npy"
    suite = ImageMetricSuite(device=device)
    summary = {}
    for name, ids in sets.items():
        out = run_dir / f"reconstructions_{name}.pt"
        metrics_file = run_dir / f"recon_metrics_{name}.npz"
        thumbs_file = run_dir / f"recon_thumbs_{name}.npz"
        have = {} if force else load_metric_cache(metrics_file, ids)
        need_clip = not skip_clip and "clip" not in have
        if not force and len(have) >= 7 and not need_clip and thumbs_file.exists():
            log.info("%s: %s already done", run_name, name)
            summary[name] = {k: float(np.mean(v)) for k, v in have.items()}
            continue
        recons = None
        # any saved reconstructions that contain these images (e.g. all 179 animals)
        for f in ([] if force else sorted(run_dir.glob("reconstructions_*.pt"))):
            try:
                d = torch.load(f, map_location="cpu", weights_only=False)
            except Exception as exc:
                log.warning("%s unreadable (%s); skipping", f.name, exc)
                continue
            saved = nsd_ids_for_rows(ws, cfg.subj, tag, d["rows"].numpy())
            if np.isin(ids, saved).all():
                where = {int(x): i for i, x in enumerate(saved)}
                recons = d["recons"][[where[int(x)] for x in ids]].half()
                log.info("%s: reusing %d reconstructions from %s", run_name, len(ids), f.name)
            del d
            gc.collect()
            if recons is not None:
                break
        if recons is None:
            if device == "cpu":
                raise SystemExit(f"{run_name}: {name} must be decoded first, which needs a "
                                 "GPU runtime (T4). Nothing was changed.")
            pos = positions_for_ids(ws, cfg.subj, tag, run_dir, ids)
            log.info("%s: decoding %d %s images (~%.0f min)", run_name, len(ids), name,
                     len(ids) * 32 / 60)
            reconstruct_for_run(run_dir / "predictions", out, ws, n_images=len(pos),
                                decoder="sdxl_unclip", device=device, num_steps=num_steps,
                                batch_size=1, positions=pos)
            d = torch.load(out, map_location="cpu", weights_only=False)
            got = nsd_ids_for_rows(ws, cfg.subj, tag, d["rows"].numpy())
            if not np.array_equal(got, ids):
                raise ValueError(f"{out.name} holds other images than requested; --force")
            recons = d["recons"].half()
            del d
        gt = load_ground_truth(images_file, np.array([row_of[int(x)] for x in ids]),
                               size=recons.shape[-1])
        np.savez(thumbs_file, image_ids=ids, recons=to_thumbs(recons.float()),
                 gt=to_thumbs(gt))
        scores = score_recons(suite, recons, gt, have, skip_clip,
                              lambda s: save_metric_cache(metrics_file, ids, s))
        summary[name] = {k: float(np.mean(v)) for k, v in scores.items()}
        del recons, gt
        gc.collect()
    return {"run": run_name, "sets": summary}


# --------------------------------------------------------------------------------------
# status of every run (CPU)
# --------------------------------------------------------------------------------------
def runs_status(ws, runs, n_animal: int = 24, n_variety: int = 24) -> list[dict]:
    """Per run: which stages are finished, and the next one to run."""
    from .assets import asset_meta_path
    from .checks import _predictions_ok, _train_done, next_stage
    from .config import load_config

    names = set_names(n_animal, n_variety)
    out = []
    for num, label, path in runs:
        if not Path(path).exists():
            continue
        cfg = load_config(path)
        tag, run = run_of(cfg)
        rd = ws["runs"] / run
        st = {"number": num, "label": label, "config": Path(path).stem, "tag": tag,
              "assets": asset_meta_path(ws, cfg.subj, tag).exists(),
              "trained": _train_done(ws, run),
              "predicted": (rd / "predictions" / "meta.json").exists() and _predictions_ok(ws, run),
              "evaluated": (rd / "per_sample_metrics.npz").exists(),
              "recon": all((rd / f"recon_metrics_{n}.npz").exists() for n in names.values())}
        if cfg.train_set is None:
            st["next"] = "done" if st["evaluated"] else "evaluate"
        else:
            nxt = next_stage(ws, cfg)
            st["next"] = ("recon-sets" if nxt == "compare-category" and not st["recon"]
                          else "done" if nxt == "compare-category" else nxt)
        out.append(st)
    return out


def format_status(rows: list[dict]) -> str:
    mark = lambda b: "yes" if b else " - "   # noqa: E731
    lines = [f"  {'#':>2} {'run':18s} {'assets':>6s} {'trained':>7s} {'predict':>7s} "
             f"{'eval':>5s} {'recon':>5s}   next", ""]
    for r in rows:
        num = "" if r["number"] is None else r["number"]
        lines.append(f"  {num:>2} {r['label'][:18]:18s} {mark(r['assets']):>6s} "
                     f"{mark(r['trained']):>7s} {mark(r['predicted']):>7s} "
                     f"{mark(r['evaluated']):>5s} {mark(r['recon']):>5s}   {r['next']}")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# compare-all (CPU)
# --------------------------------------------------------------------------------------
def _star(p: float) -> str:
    return "*" if p is not None and np.isfinite(p) and p < 0.05 else " "


def compare_all(ws, runs, n_animal: int = 24, n_variety: int = 24, subj: int = 1,
                figure: bool = True) -> dict:
    """One table of every finished run vs session 1 (see top)."""
    from .categories import load_object_table
    from .compare_category import _load_scores, align, nsd_ids_for_rows
    from .stats import paired_tests as paired   # t-test + Wilcoxon (no bootstrap: fast)
    from .config import load_config
    from .metric_meta import HIGHER_IS_BETTER, IMAGE_METRICS
    from .trials import prepare_trial_pool

    table, _ = load_object_table(ws)
    pool, _ = prepare_trial_pool(ws, subj=subj)
    animal = animal_test_ids(table, pool.test_image_ids)
    sets = image_sets(ws, subj, n_animal, n_variety)

    loaded = []
    for num, label, path in runs:
        if not Path(path).exists():
            continue
        cfg = load_config(path)
        tag, run_name = run_of(cfg)
        run_dir = ws["runs"] / run_name
        entry = {"number": num, "label": label, "run": run_name, "tag": tag,
                 "retrieval": None, "recon": {}}
        if (run_dir / "per_sample_metrics.npz").exists():
            sc = _load_scores(run_dir)
            ids = nsd_ids_for_rows(ws, subj, tag, sc["rows"])
            entry["retrieval"] = (ids, sc)
        for name, want in sets.items():
            f = run_dir / f"recon_metrics_{name}.npz"
            if f.exists():
                with np.load(f) as z:
                    if np.array_equal(z["image_ids"], want):
                        entry["recon"][name] = {k: z[k] for k in z.files if k != "image_ids"}
            t = run_dir / f"recon_thumbs_{name}.npz"
            if t.exists():
                entry.setdefault("thumbs", {})[name] = t
        loaded.append(entry)
    base = next((e for e in loaded if e["number"] == 0), None)

    groups = {"animal": animal, "other": np.setdiff1d(pool.test_image_ids, animal),
              "all": np.asarray(pool.test_image_ids)}
    retrieval_rows, recon_rows = [], []
    for e in loaded:
        if e["retrieval"] is not None:
            ids, sc = e["retrieval"]
            row = {"number": e["number"], "label": e["label"], "run": e["run"]}
            for g, gids in groups.items():
                for metric in ("two_way_clip", "cosine"):
                    if g in ("animal", "other") and metric == "cosine":
                        continue
                    mask = np.isin(ids, gids)
                    row[f"{g}_{metric}"] = float(sc[metric][mask].mean())
                    if base is not None and base["retrieval"] is not None and e is not base:
                        bids, bsc = base["retrieval"]
                        ia, ib, common = align(ids, bids)
                        m = np.isin(common, gids)
                        r = paired(sc[metric][ia][m], bsc[metric][ib][m])
                        row[f"{g}_{metric}_diff"] = r["mean_diff"]
                        row[f"{g}_{metric}_p"] = r["t_p"]
            retrieval_rows.append(row)
        for name, scores in e["recon"].items():
            row = {"number": e["number"], "label": e["label"], "set": name}
            for metric in IMAGE_METRICS:
                if metric in scores:
                    row[metric] = float(np.mean(scores[metric]))
                    b = base["recon"].get(name, {}) if base else {}
                    if metric in b and e is not base:
                        r = paired(scores[metric], b[metric])
                        row[f"{metric}_diff"] = r["mean_diff"]
                        row[f"{metric}_p"] = r["t_p"]
            recon_rows.append(row)

    res = {"n_animal": n_animal, "n_variety": n_variety, "runs": [e["run"] for e in loaded],
           "retrieval": retrieval_rows, "recon": recon_rows,
           "higher_is_better": {m: bool(HIGHER_IS_BETTER[m]) for m in IMAGE_METRICS},
           "figures": {}}
    out_dir = ws["results"] / "all_runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / f"compare_all_a{n_animal}_v{n_variety}.json", res)
    if figure:
        for name in sets:
            entries = [e for e in loaded if name in e.get("thumbs", {})]
            if entries:
                try:
                    res["figures"][name] = str(figure_sets(entries, name, out_dir / f"{name}.png"))
                except Exception as exc:
                    log.warning("figure %s failed (%s: %s)", name, type(exc).__name__, exc)
        write_json(out_dir / f"compare_all_a{n_animal}_v{n_variety}.json", res)
    return res


def figure_sets(entries, name: str, out: Path, max_cols: int = 24) -> Path:
    from .report import _mpl

    plt = _mpl()
    first = np.load(entries[0]["thumbs"][name])
    gt, n = first["gt"], min(max_cols, len(first["gt"]))
    rows = 1 + len(entries)
    fig, axes = plt.subplots(rows, n, figsize=(0.75 * n, 0.8 * rows), squeeze=False)
    labels = ["ground truth"] + [f"{e['number']}. {e['label']}" if e["number"] is not None
                                 else e["label"] for e in entries]
    for i in range(rows):
        imgs = gt if i == 0 else np.load(entries[i - 1]["thumbs"][name])["recons"]
        for j in range(n):
            ax = axes[i, j]
            ax.imshow(imgs[j])
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
        axes[i, 0].set_ylabel(labels[i], rotation=0, ha="right", va="center", fontsize=7)
    fig.suptitle(f"{name}: every run's reconstructions", fontsize=9)
    fig.savefig(out)
    plt.close(fig)
    return out


def format_compare_all(res: dict) -> str:
    lines = ["RETRIEVAL on the test images (from each run's saved scores; diff = run minus "
             "session-1, * = p < 0.05)", ""]
    cols = [("animal_two_way_clip", "animal 2-way"), ("other_two_way_clip", "other 2-way"),
            ("all_two_way_clip", "all 2-way"), ("all_cosine", "all cos")]
    lines.append(f"  {'#':>2} {'run':18s}" + "".join(f"{h:>21s}" for _, h in cols))
    for r in res["retrieval"]:
        cells = ""
        for k, _ in cols:
            v = r.get(k)
            d = r.get(f"{k}_diff")
            cells += (f"{v:9.4f}" if v is not None else f"{'-':>9s}") + (
                f" ({d:+.4f}){_star(r.get(f'{k}_p'))}" if d is not None else " " * 12)
        num = "" if r["number"] is None else r["number"]
        lines.append(f"  {num:>2} {r['label'][:18]:18s}{cells}")
    from .metric_meta import IMAGE_METRICS

    for name in sorted({r["set"] for r in res["recon"]}):
        lines += ["", f"IMAGE METRICS on {name} (effnet/swav: lower is better; "
                      f"diff vs session-1, * = p < 0.05)", ""]
        lines.append(f"  {'#':>2} {'run':18s}" + "".join(f"{m:>17s}" for m in IMAGE_METRICS))
        for r in [r for r in res["recon"] if r["set"] == name]:
            cells = ""
            for m in IMAGE_METRICS:
                v, d = r.get(m), r.get(f"{m}_diff")
                cells += ((f"{v:7.3f}" if v is not None else f"{'-':>7s}")
                          + (f"({d:+.3f}){_star(r.get(f'{m}_p'))}" if d is not None else " " * 10))
            num = "" if r["number"] is None else r["number"]
            lines.append(f"  {num:>2} {r['label'][:18]:18s}{cells}")
    if res["figures"]:
        lines += [""] + [f"figure {k}: {v}" for k, v in res["figures"].items()]
    if not res["recon"]:
        lines += ["", "(no reconstructions yet: run `recon-sets` for each run)"]
    return "\n".join(lines)

