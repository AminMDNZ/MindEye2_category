"""Check, before a long stage, everything that could make it fail late.

Every failure so far in this project was something that could have been known at the
start but was only discovered at the end: a prediction file Drive had not finished
saving, a quick-look file in the way, a missing package, too little RAM for the last
metric, a workspace that was not persistent storage. `run_checks` looks for all of
those up front and says what to do about each.

    python -m mindeye_lora.cli check --config configs/category_animal.yaml
    python -m mindeye_lora.cli check --config ... --stage recon-category

Without `--stage` it checks the next stage that is not done yet. The long commands
(precompute, train, predict, recon-category) run the same checks for their own stage
first and stop before starting if anything would fail (`--skip_check` overrides).

Results: OK, WARN (works, but read the note) and FAIL (would not finish: fix first).
A FAIL is only reported for problems that are certain; anything uncertain is a WARN.

The machine is probed through `Probes`, so the rules are testable without a GPU.
"""
from __future__ import annotations

import importlib
import importlib.util
import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from .utils import read_json

GB = 1024 ** 3
STAGES = ("score-pool", "score-betas", "assets", "precompute", "train", "predict", "evaluate",
          "compare-category", "recon-category")

# Needs per stage, measured in this project (T4, 12.7 GB Colab RAM) plus headroom.
GPU_GB = {"precompute": 8, "train": 10, "predict": 8, "evaluate": 4, "recon-category": 12,
          "score-pool": 12}
RAM_GB = {"recon-category-clip": 16, "score-betas": 8}
DISK_GB = {"assets": 8, "precompute": 3, "train": 1, "predict": 3, "recon-category": 2,
           "score-pool": 1, "score-betas": 1}
DECODER_DOWNLOAD_GB = 30   # 18 GB download + ~9 GB fp16 shards while both exist
CLIP_MODEL_GB = 11         # bigG weights in the HF cache, if not cached yet


@dataclass
class Check:
    name: str
    status: str            # "ok" | "warn" | "fail"
    detail: str
    fix: str = ""


@dataclass
class Probes:
    """How the machine is inspected. Tests replace these with fakes."""

    in_colab: Callable[[], bool]
    drive_mounted: Callable[[], bool]
    disk_free_gb: Callable[[Path], float]
    ram_total_gb: Callable[[], float | None]
    gpu_total_gb: Callable[[], float | None]
    can_import: Callable[[str], tuple[bool, str]]

    @classmethod
    def real(cls) -> "Probes":
        from .capacity import gpu_capacity_bytes
        from .env import drive_mounted, in_colab

        def disk(path: Path) -> float:
            p = Path(path)
            while not p.exists() and p != p.parent:
                p = p.parent
            return shutil.disk_usage(p).free / GB

        def ram() -> float | None:
            try:
                with open("/proc/meminfo") as fh:
                    for line in fh:
                        if line.startswith("MemTotal:"):
                            return int(line.split()[1]) * 1024 / GB
            except OSError:
                pass
            return None

        def gpu() -> float | None:
            b = gpu_capacity_bytes()
            return None if b is None else b / GB

        def can_import(name: str) -> tuple[bool, str]:
            if importlib.util.find_spec(name) is None:
                return False, "not installed"
            try:
                importlib.import_module(name)
                return True, ""
            except Exception as exc:     # installed but broken (e.g. CUDA mismatch)
                return False, f"{type(exc).__name__}: {str(exc)[:120]}"

        return cls(in_colab=in_colab, drive_mounted=drive_mounted, disk_free_gb=disk,
                   ram_total_gb=ram, gpu_total_gb=gpu, can_import=can_import)


# --------------------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------------------
def _npy_ok(path: Path, rows: int | None = None) -> tuple[bool, str]:
    """Readable .npy whose header and size agree (catches Drive-truncated files)."""
    path = Path(path)
    if not path.exists():
        return False, "missing"
    try:
        arr = np.load(path, mmap_mode="r")
    except Exception as exc:
        return False, f"unreadable ({type(exc).__name__}: {str(exc)[:80]})"
    if rows is not None and arr.shape[0] != rows:
        return False, f"has {arr.shape[0]} rows, expected {rows}"
    return True, f"{tuple(arr.shape)}"


def _json_ok(path: Path) -> tuple[bool, str]:
    path = Path(path)
    if not path.exists():
        return False, "missing"
    try:
        json.loads(path.read_text())
        return True, ""
    except Exception as exc:
        return False, f"unreadable ({type(exc).__name__})"


def _runs(cfg, tag: str | None = None) -> list[tuple[str, str, int]]:
    """(run name, arm, seed) for every run the config trains."""
    tag = tag or cfg.data_tag
    return [(f"subj{cfg.subj:02d}_{tag}_{a.name}_seed{s}", a.name, s)
            for s in cfg.seeds for a in cfg.arms]


def _train_done(ws, run: str) -> bool:
    r = read_json(ws["runs"] / run / "result.json")
    return bool(r and r.get("completed"))


def _predictions_ok(ws, run: str) -> bool:
    from .evaluate import PredictionStore   # needs torch only for its module imports

    return PredictionStore.is_complete(ws["runs"] / run / "predictions")


def next_stage(ws, cfg) -> str:
    """The first stage of this config that is not finished."""
    from .assets import asset_meta_path

    tag = cfg.data_tag
    if not asset_meta_path(ws, cfg.subj, tag).exists():
        if _needs_scores(cfg) and _scores_state(ws, cfg)[0] != "ok":
            return "score-pool"
        if _needs_beta_scores(cfg) and not _beta_scores_ok(ws, cfg):
            return "score-betas"
        return "assets"
    if not (ws["data"] / f"subj{cfg.subj:02d}_clip_{tag}.npy").exists():
        return "precompute"
    runs = [r for r, _, _ in _runs(cfg)]
    if not all(_train_done(ws, r) for r in runs):
        return "train"
    if not all((ws["runs"] / r / "predictions" / "meta.json").exists() for r in runs):
        return "predict"
    if not all((ws["runs"] / r / "per_sample_metrics.npz").exists() for r in runs):
        return "evaluate"
    return "compare-category" if cfg.train_set else "evaluate"


# --------------------------------------------------------------------------------------
# the checks
# --------------------------------------------------------------------------------------
def run_checks(ws, cfg, stage: str, probes: Probes | None = None,
               baseline_tag: str = "1sess", use_drive: bool = True,
               skip_clip_metric: bool = False,
               only_runs: list[str] | None = None) -> list[Check]:
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {STAGES}, got {stage!r}")
    p = probes or Probes.real()
    out: list[Check] = []
    add = lambda *a: out.append(Check(*a))   # noqa: E731

    # -- storage ---------------------------------------------------------------------
    root = Path(ws.root)
    if p.in_colab():
        if p.drive_mounted() and str(root).startswith("/content/drive"):
            add("workspace", "ok", f"{root} (Google Drive)")
        elif not use_drive:
            add("workspace", "warn", f"{root} is Colab's temporary disk (--no-drive)",
                "Everything here is deleted when the runtime disconnects.")
        else:
            add("workspace", "fail", f"{root} is not on a mounted Google Drive",
                "Run `from google.colab import drive; drive.mount('/content/drive')` in "
                "a notebook cell, then this again.")
    else:
        add("workspace", "ok", f"{root} (local disk)")
    try:
        probe = root / ".write_check"
        probe.write_text("ok")
        ok = probe.read_text() == "ok"
        probe.unlink()
        add("workspace writable", "ok" if ok else "fail", "write/read test",
            "" if ok else "Check permissions and free space of the workspace.")
    except OSError as exc:
        add("workspace writable", "fail", str(exc)[:120], "Check the workspace path.")

    # recon-category with everything already decoded and scored only prints the table
    # and draws the figure: no GPU, decoder or extra RAM needed.
    recon_left = (recon_work_left(ws, cfg, baseline_tag, skip_clip_metric)
                  if stage == "recon-category" else None)
    nothing_to_compute = recon_left == []

    need = DISK_GB.get(stage, 0)
    if (stage == "recon-category" and not nothing_to_compute
            and not (ws["assets"] / "unclip6_fp16_shards" / "index.json").exists()):
        need += DECODER_DOWNLOAD_GB
    free = p.disk_free_gb(root)
    add("disk space", "ok" if free >= need else "fail", f"{free:.0f} GB free, ~{need} GB needed",
        "" if free >= need else "Free disk space or use a bigger disk.")

    # -- hardware ---------------------------------------------------------------------
    if nothing_to_compute:
        add("GPU", "ok", "not needed: reconstructions and metrics of both runs are saved")
    elif stage in GPU_GB:
        if recon_left:
            add("work left", "ok", "; ".join(recon_left))
        gpu = p.gpu_total_gb()
        if gpu is None:
            add("GPU", "fail", "no CUDA GPU visible",
                "Switch to a GPU runtime (Colab: Runtime -> Change runtime type -> T4 GPU).")
        else:
            ok = gpu >= GPU_GB[stage] - 0.5   # a "16 GB" card reports ~15 GB
            add("GPU", "ok" if ok else "fail", f"{gpu:.1f} GB, ~{GPU_GB[stage]} GB needed",
                "" if ok else "Use a GPU with more memory.")
    if stage == "score-betas":
        ram = p.ram_total_gb()
        need_ram = RAM_GB["score-betas"]
        ok = ram is None or ram >= need_ram
        add("RAM", "ok" if ok else "fail",
            f"{ram:.1f} GB, ~{need_ram} GB needed" if ram else "unknown (not Linux)",
            "" if ok else "Use a machine with more RAM (all ~27,000 betas are read).")
    if stage == "recon-category" and not skip_clip_metric and not nothing_to_compute:
        ram = p.ram_total_gb()
        need_ram = RAM_GB["recon-category-clip"]
        if ram is not None and ram < need_ram:
            add("RAM (CLIP metric)", "warn", f"{ram:.1f} GB, ~{need_ram} GB advised",
                "The CLIP image metric may be killed for lack of memory. Use "
                "--skip_clip_metric now (the other 7 metrics are saved) and add CLIP "
                "later on a machine with more RAM.")
        else:
            add("RAM (CLIP metric)", "ok", "enough" if ram else "unknown (not Linux)")

    # -- packages ---------------------------------------------------------------------
    pkgs = {"assets": ["h5py", "huggingface_hub"], "precompute": ["torch", "open_clip"],
            "train": ["torch"], "predict": ["torch"], "evaluate": ["torch"],
            "recon-category": ["torch", "open_clip"],
            "score-pool": ["torch", "open_clip", "h5py", "huggingface_hub"],
            "score-betas": ["h5py", "huggingface_hub"]}.get(stage, [])
    if stage == "train" and str(getattr(cfg, "optimizer", "")).endswith("8bit"):
        pkgs.append("bitsandbytes")
    for name in pkgs:
        ok, why = p.can_import(name)
        add(f"package {name}", "ok" if ok else "fail", why or "importable",
            "" if ok else f"pip install {name}  (or rerun setup/colab_setup.sh)")

    # -- inputs of this stage ---------------------------------------------------------
    out.extend(_input_checks(ws, cfg, stage, baseline_tag, only_runs))
    return out


LIGHT_IMAGE_METRICS = ("pixcorr", "ssim", "alexnet2", "alexnet5", "inception", "effnet",
                       "swav")


def recon_work_left(ws, cfg, baseline_tag: str = "1sess",
                    skip_clip_metric: bool = False) -> list[str] | None:
    """What `recon-category` (all category test images) would still compute.

    [] = nothing: both runs have saved metrics for exactly these images, so the stage
    only prints and draws. None = cannot tell (e.g. no selection record yet); treated
    as work left. Reads only the small metric files, never the reconstructions."""
    if not getattr(cfg, "train_set", None):
        return None
    try:
        from .trainsets import selection_path
        sel = read_json(selection_path(ws, cfg.subj, cfg.data_tag)) or {}
        ids = np.sort(np.asarray(sel["category_test_image_ids"], dtype=np.int64))
    except Exception:
        return None
    wanted = set(LIGHT_IMAGE_METRICS) | (set() if skip_clip_metric else {"clip"})
    arm, left = cfg.arms[0].name, []
    for t in (cfg.data_tag, baseline_tag):
        run_dir = ws["runs"] / f"subj{cfg.subj:02d}_{t}_{arm}_seed0"
        have: set[str] = set()
        for f in sorted(run_dir.glob("recon_metrics_*.npz")):
            try:
                with np.load(f) as z:
                    if np.array_equal(np.asarray(z["image_ids"]), ids):
                        have |= {k for k in z.files if k != "image_ids"}
            except Exception:     # truncated: counts as missing
                continue
        missing = wanted - have
        if missing:
            what = ("decode + score" if not have and not any(run_dir.glob("reconstructions_*.pt"))
                    else "score " + ", ".join(sorted(missing)))
            left.append(f"{run_dir.name}: {what}")
    return left


def _needs_scores(cfg) -> bool:
    ts = getattr(cfg, "train_set", None) or {}
    return ts.get("kind") == "active" and ts.get("strategy", "hardest") == "hardest"


def _needs_beta_scores(cfg) -> bool:
    return (getattr(cfg, "train_set", None) or {}).get("kind") == "betas"


def _beta_scores_ok(ws, cfg) -> bool:
    from .betas import beta_scores_path, load_beta_scores

    return load_beta_scores(beta_scores_path(ws, cfg.subj)) is not None


def _scores_state(ws, cfg) -> tuple[str, str]:
    """('ok' | 'partial' | 'missing', detail) of the pool scores this config needs."""
    from .active import load_scores, scores_path

    scorer = (cfg.train_set or {}).get("scorer", "1sess")
    d = load_scores(scores_path(ws, cfg.subj, scorer))
    if d is None:
        return "missing", ""
    if d["complete"]:
        return "ok", ""
    return "partial", f"{d['done_chunks']}/{d['total_chunks']} chunks"


def _input_checks(ws, cfg, stage: str, baseline_tag: str,
                  only_runs: list[str] | None = None) -> list[Check]:
    from .assets import asset_meta_path

    out: list[Check] = []
    add = lambda *a: out.append(Check(*a))   # noqa: E731
    tag, subj = cfg.data_tag, cfg.subj
    meta_path = asset_meta_path(ws, subj, tag)

    if stage == "score-pool":
        if not _needs_scores(cfg):
            add("config", "fail", "not an active-learning config (kind: active, "
                "strategy: hardest)", "Use configs/active_hard_688.yaml.")
            return out
        from .trainsets import TrainSetSpec

        spec = TrainSetSpec.from_dict(cfg.train_set)
        ok, why = _json_ok(asset_meta_path(ws, subj, spec.scorer))
        add(f"scorer assets ({spec.scorer})", "ok" if ok else "fail", why or "found",
            "" if ok else f"Run `assets` for the {spec.scorer} config (configs/main.yaml).")
        arm = cfg.arms[0]
        run = f"subj{subj:02d}_{spec.scorer}_{arm.name}_seed0"
        w = ws["runs"] / run / ("weights_full.pt" if arm.mode == "full" else "adapter.pt")
        add("scorer model", "ok" if w.is_file() else "fail",
            run if w.is_file() else f"{run}: no {w.name}",
            "" if w.is_file() else "Train that run first (configs/main.yaml).")
        state, detail = _scores_state(ws, cfg)
        add("pool scores", "ok", {"ok": "already complete (nothing to do)",
                                  "partial": f"partly done ({detail}); will resume",
                                  "missing": "not started"}[state])
        return out

    if stage == "score-betas":
        ok = _beta_scores_ok(ws, cfg)
        add("beta scores", "ok", "already computed (nothing to do)" if ok else "not computed yet")
        return out

    if stage == "assets":
        add("training set", "ok", cfg.train_set_description())
        if _needs_beta_scores(cfg):
            ok = _beta_scores_ok(ws, cfg)
            add("beta scores", "ok" if ok else "fail", "computed" if ok else "missing",
                "" if ok else "Run `score-betas` with this config first.")
        if _needs_scores(cfg):
            state, detail = _scores_state(ws, cfg)
            add("pool scores", "ok" if state == "ok" else "fail",
                "complete" if state == "ok" else (detail or "missing"),
                "" if state == "ok" else "Run `score-pool` with this config first.")
        return out

    ok, why = _json_ok(meta_path)
    add("assets", "ok" if ok else "fail", why or meta_path.name,
        "" if ok else "Run the `assets` stage first.")
    if not ok:
        return out
    meta = read_json(meta_path)
    n_img = meta.get("n_unique_images")
    files = {k: Path(v) for k, v in meta.get("files", {}).items()}

    if stage in ("precompute", "train", "predict"):
        for key, rows in (("images", n_img), ("image_index", n_img), ("voxels", None),
                          ("behav_train", meta.get("n_train_trials")),
                          ("behav_test", meta.get("n_test_trials"))):
            local = ws["data"] / files[key].name if key in files else None
            ok, why = _npy_ok(local, rows) if local else (False, "not in metadata")
            add(f"data {key}", "ok" if ok else "fail", why,
                "" if ok else "Run `assets` again (with --force if it says done).")
        ckpt = ws["assets"] / Path(files.get("pretrain_ckpt", "")).name
        ok = ckpt.is_file() and ckpt.stat().st_size > 1 * GB
        add("pretrained checkpoint", "ok" if ok else "fail",
            f"{ckpt.name}" + ("" if ok else " missing or too small"),
            "" if ok else "Run `assets` again; it re-downloads the checkpoint.")

    if stage in ("train", "predict"):
        emb = ws["data"] / f"subj{subj:02d}_clip_{tag}.npy"
        ok, why = _npy_ok(emb, n_img)
        add("CLIP targets", "ok" if ok else "fail", why,
            "" if ok else "Run `precompute` (with --force if the file is damaged).")

    selected = [r for r in _runs(cfg) if only_runs is None or r[0] in only_runs]
    if stage == "predict":
        for run, _, _ in selected:
            ok = _train_done(ws, run)
            add(f"trained {run}", "ok" if ok else "fail", "finished" if ok else "not finished",
                "" if ok else "Run `train` until it reports the run done.")

    if stage == "evaluate":
        for run, _, _ in selected:
            ok = _predictions_ok(ws, run)
            add(f"predictions {run}", "ok" if ok else "fail",
                "complete" if ok else "missing or incomplete",
                "" if ok else "Run `predict` again: it detects and redoes incomplete files.")

    if stage in ("compare-category", "recon-category"):
        if not cfg.train_set:
            add("config", "fail", "no train_set", "Use a category config.")
            return out
        from .trainsets import selection_path

        ok, why = _json_ok(selection_path(ws, subj, tag))
        add("selection record", "ok" if ok else "fail", why or "found",
            "" if ok else "Run `assets` for this config.")
        arm, seed = cfg.arms[0].name, 0
        for label, t in (("this run", tag), ("baseline", baseline_tag)):
            run = f"subj{subj:02d}_{t}_{arm}_seed{seed}"
            idx = ws["data"] / f"subj{subj:02d}_coco_idx_{t}.npy"
            ok, why = _npy_ok(idx)
            add(f"{label} image index", "ok" if ok else "fail", why,
                "" if ok else f"Run `assets` for the {t} config.")
            if stage == "compare-category":
                f = ws["runs"] / run / "per_sample_metrics.npz"
                ok = f.exists()
                add(f"{label} scores", "ok" if ok else "fail", run if ok else f"{run}: missing",
                    "" if ok else "Run `predict` and `evaluate` for it.")
            ok = _predictions_ok(ws, run)
            add(f"{label} predictions", "ok" if ok else "fail",
                run + (" complete" if ok else ": missing or incomplete"),
                "" if ok else "Run `predict` for it: it detects and redoes incomplete files.")
    return out


# --------------------------------------------------------------------------------------
# output
# --------------------------------------------------------------------------------------
MARK = {"ok": "OK  ", "warn": "WARN", "fail": "FAIL"}


def format_checks(checks: list[Check], stage: str) -> str:
    lines = [f"checks before `{stage}`:"]
    for c in checks:
        lines.append(f"  {MARK[c.status]}  {c.name:28s} {c.detail}")
        if c.fix and c.status != "ok":
            lines.append(f"        -> {c.fix}")
    fails = sum(c.status == "fail" for c in checks)
    warns = sum(c.status == "warn" for c in checks)
    lines.append("")
    lines.append(f"  READY for `{stage}`" + (f" ({warns} warning(s) above)" if warns else "")
                 if not fails else f"  NOT READY: fix the {fails} FAIL item(s) above first")
    return "\n".join(lines)


def require_ready(ws, cfg, stage: str, **kw) -> None:
    """Run the checks for `stage`; print them and stop before starting on any FAIL."""
    checks = run_checks(ws, cfg, stage, **kw)
    text = format_checks(checks, stage)
    print(text, flush=True)
    if any(c.status == "fail" for c in checks):
        raise SystemExit(f"Stopped before `{stage}` started; nothing was changed. "
                         "Fix the FAIL items (or pass --skip_check to override).")
