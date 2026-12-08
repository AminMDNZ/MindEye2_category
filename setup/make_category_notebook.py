"""Writes the category-experiment notebooks (Colab and local PC).

    python setup/make_category_notebook.py
"""
import json
import sys

LOCAL = "--local" in sys.argv
cells = []
def md(t): cells.append({"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)})
def code(t): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(True)})

md("""
# MindEye2 · which training data helps fine-tuning? (subject 1, LoRA r16)

Every run fine-tunes the same pretrained MindEye2 with the same LoRA (rank 16, lr 1e-3,
150 epochs) on ~690 trials. **Only the choice of training trials differs.** All runs are
tested on the same 1,000 test images.

**How to use this notebook**

1. """ + ("Local PC: set the 3 paths in the first cell once." if LOCAL else "Runtime → Change runtime type → **L4 GPU** (Colab Pro: about 2x a T4's speed for 1.4x the units per hour, so the cheapest per run; A100 is fastest but ~4.5x the units). A T4 works too.") + """
2. Every session: run **section 0** (Setup).
3. Section 1 shows what is finished. Section 3 runs one experiment: set `RUN`, then run
   its cells top to bottom. Every stage resumes where it stopped and skips what is done.
4. """ + ("At the very end: the **last cell** packs the results for upload." if LOCAL else "At the end of every session: run the **last cell** (makes sure everything reached Drive).") + """

""" + ("Everything is computed from scratch on this PC and saved in the local workspace; nothing connects to Google Drive. At the end, `bundle` packs the results into one zip that you copy to your own computer and upload to Drive.\n\n**Order on this PC:** section 0 → section 3 with `RUN = 0` (the baseline) → section 2 (smoke test) → section 3 with `RUN = 1, 2, 3, …` → section 4 → the last cell." if LOCAL else "Everything is saved in `MyDrive/mindeye2_lora`.") + """ Stages check their inputs before starting
and stop with a clear message instead of failing after a long run.
""")

md("## 0 · Setup (every session)")
if LOCAL:
    code("""
import os
# --- set these once ---------------------------------------------------------------
os.environ["MINDEYE_LORA_ROOT"] = os.path.expanduser("~/mindeye2_lora")         # workspace, fast local disk
os.environ["MINDEYE_LORA_CACHE"] = os.path.expanduser("~/.cache/mindeye_lora")  # model weights, big downloads
REPO = os.path.expanduser("~/MindEye2_category")
# ------------------------------------------------------------------------------------
W = os.environ["MINDEYE_LORA_ROOT"]
if not os.path.isdir(f"{REPO}/.git"):
    !git clone https://github.com/AminMDNZ/MindEye2_category.git {REPO}
%cd {REPO}
!git pull
""")
    code("""
# once per machine (and after updates to the setup): packages; PyTorch with CUDA first
!bash setup/local_setup.sh
""")
else:
    code("""
from google.colab import drive
drive.mount('/content/drive')
""")
    code("""
import os
REPO = "/content/MindEye2_category"
W = os.environ.get("MINDEYE_LORA_ROOT", "/content/drive/MyDrive/mindeye2_lora")
if not os.path.isdir(f"{REPO}/.git"):
    !git clone https://github.com/AminMDNZ/MindEye2_category.git {REPO}
%cd {REPO}
!git pull
!bash setup/colab_setup.sh
""")
    code("""
# which GPU did Colab give you, and how long may training run in one go
import torch, psutil
g = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None
print(f"GPU: {g.name}, {g.total_memory / 1e9:.1f} GB" if g else "NO GPU: Runtime -> Change runtime type")
print(f"RAM: {psutil.virtual_memory().total / 1e9:.1f} GB")
BUDGET = 600   # minutes of training per call: Colab Pro sessions last long enough. Free tier: 150
# the units per hour are shown in Colab's Resources panel (top right: RAM / Disk -> resources)
""")
code("""
# optional: the code's own tests (~1 min, expect "passed", no "failed")
!pytest tests/ -q
""")

md("""
## 1 · The runs and what is finished

| # | run | training data (~690 trials, LoRA r16) | compared with |
|---|---|---|---|
| 0 | session 1 | the 688 trials of session 1 (536 mixed images) — the standard fine-tuning | — |
| 1 | animal 700×1 | 700 different animal-only images, first viewing, all 40 sessions | 0 |
| 2 | animal g0 229×3 | 229 of those animals, all 3 betas each | 1 |
| 3 | animal g1 229×3 | 229 *other* animals, all 3 betas each | 1, 2 |
| 4 | balanced | 688 images, ~57 from each of the 12 categories | 0, 6 |
| 5 | active hardest | 688 images the session-1 model decodes worst | 6 |
| 6 | active random | 688 random images (the control for 4, 5, 7-9) | 0 |
| 7 | betas reliable | the cleanest beta of the most reliable images | 6 |
| 8 | betas diverse | betas spread over the whole response space ("cover most") | 6 |
| 9 | betas rel+div | diverse among the more reliable half | 6 |
| 10 | animal reliable | 7, animal-only images | 1 |
| 11 | animal diverse | 8, animal-only images | 1 |
| 12 | animal rel+div | 9, animal-only images | 1 |
| 13 | animal hardest | 5, animal-only images | 1 |
| 14 | animal 3/4 mix | 525 animal-only + 175 from the other 11 categories | 1 |

`next` = the next stage to run for that run (`done` = finished).
""")
code("!python -m mindeye_lora.cli runs")

if not LOCAL:
    md("""
## 2 · Checks before the long runs (once)

Most of the smoke test already passed (5 Dec): beta scores, a tiny run end to end,
decoding + all 8 image metrics, the all-runs table. Three checks are left:

1. `score-pool` on 600 images: the GPU scoring of runs 5 and 13 (~10 min).
2. `smoke-select`: builds the training set of **every** run (1-14) with 24 images and
   checks it. Must end with **`14/14 OK`** (~2 min, writes nothing).
3. The CLIP metric on all **179** reconstructions of run 1: the case that ran out of RAM
   before, now fixed. Must print a table **with a `clip` row** (~10 min).
4. `smoke-select --full`: the same, at each run's **real** size (CPU, ~2 min). Catches
   a pool too small for its run, which 24 images cannot show. Runs 5 and 13 say
   "skipped" until the full score-pool exists. Must end with no FAILED.
""")
    code("!python -m mindeye_lora.cli score-pool --config configs/active_hard_688.yaml --max_images 600")
    code("!python -m mindeye_lora.cli smoke-select")
    code("!python -m mindeye_lora.cli recon-category --config configs/category_animal.yaml")
    code("!python -m mindeye_lora.cli smoke-select --full")
    md("""
### Full smoke test (already passed; rerun only after a big code change)
""")
else:
    md("""
## 2 · Smoke test of all runs (~1¼ h, once, after run 0 and before the long runs)

1. `score-betas`: the real one (~1 min); every betas run (7-12) reuses it.
2. `score-pool` on 600 images: quick test of the GPU scoring.
3. `smoke-select`: builds the training set of **every** run (1-14) with 24 images from the
   real data and checks it. Must end with **`14/14 OK`**. Writes nothing. Then
   `smoke-select --full` does it at each run's real size (no FAILED; runs 5 and 13 say
   "skipped" until the full score-pool exists).
4. One tiny run end to end (24 chosen animal betas, 3 epochs), reconstruction + all 8
   image metrics (CLIP included) on 2+2 images, and the all-runs table on them.
5. Clean-up of the smoke files.
""")
code("!python -m mindeye_lora.cli score-betas --config configs/smoke_betas.yaml")
code("!python -m mindeye_lora.cli score-pool --config configs/active_hard_688.yaml --max_images 600")
code("!python -m mindeye_lora.cli smoke-select")
code("!python -m mindeye_lora.cli smoke-select --full")
code("""
S = "--config configs/smoke_betas.yaml"
!python -m mindeye_lora.cli assets $S
!python -m mindeye_lora.cli precompute $S
!python -m mindeye_lora.cli train $S
!python -m mindeye_lora.cli predict $S --prior_timesteps 2
!python -m mindeye_lora.cli evaluate $S
!python -m mindeye_lora.cli compare-category $S
""")
code("""
!python -m mindeye_lora.cli recon-sets $S --n_animal 2 --n_variety 2
!python -m mindeye_lora.cli recon-sets --config configs/session1_r16.yaml --n_animal 2 --n_variety 2
!python -m mindeye_lora.cli compare-all --n_animal 2 --n_variety 2 --extra_configs smoke_betas
from IPython.display import Image, display
display(Image(f"{W}/results/all_runs/variety-test-n2.png"))
""")
code("""
# clean-up: deletes only the smoke tests' files (prints each one)
import glob, json, os, shutil
for T in ["bt-reldiv-24-s0-inanimalonly", "cat-animal-only-24-all-s0-of700g0"]:
    gone = (glob.glob(f"{W}/data/*{T}*") + glob.glob(f"{W}/runs/*{T}*") + glob.glob(f"{W}/results/{T}")
            + glob.glob(f"/content/mindeye_cache/data/*{T}*"))
    for p in gone:
        print("delete", p)
        shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
    m = f"{W}/MANIFEST.json"
    if os.path.exists(m):
        d = json.load(open(m))
        d["stages"] = {k: v for k, v in d.get("stages", {}).items() if T not in k}
        json.dump(d, open(m, "w"), indent=2)
for p in (glob.glob(f"{W}/runs/*/*-n2.*") + glob.glob(f"{W}/results/all_runs/*-n2.png")
          + glob.glob(f"{W}/results/all_runs/compare_all_a2_v2.json")):
    print("delete", p)
    os.remove(p)
print("done (the beta scores and the 600-image pool scores are kept)")
""")

md("""
## 3 · Run one experiment

Set `RUN` to the run's number (""" + ("0-14; start with 0, the baseline" if LOCAL else "1-14") + """) and run the cells below in order. Each cell skips
what is already done, so after a disconnect: section 0, this first cell, then continue.

* **train** takes ~2.5 h on a T4 (~1.2 h on an L4) and stops cleanly at its time budget
  (`BUDGET`, set in section 0); if its last line does not say the run is done, run the
  train cell again (it resumes).
* **prepare** is only needed by runs 5 and 13 (`score-pool`, GPU ~45-60 min) and 7-12
  (`score-betas`, ~10-20 min); both are done once and shared.
""")
code("""
RUN = """ + ("0" if LOCAL else "3") + """          # <- the run to work on

PLAN = {   # run: (config, what to compare it with besides session 1)
    0: ("session1_r16", []),           # the baseline: train it first
    1: ("category_animal", []),
    2: ("category_animal_repeats_g0", ["cat-animal-only-700-first-s0"]),
    3: ("category_animal_repeats_g1", ["cat-animal-only-700-first-s0", "cat-animal-only-229-all-s0-of700g0"]),
    4: ("balanced_688", ["al-random-688-first-1sess-s0"]),
    5: ("active_hard_688", ["al-random-688-first-1sess-s0"]),
    6: ("active_random_688", []),
    7: ("betas_reliable_688", ["al-random-688-first-1sess-s0"]),
    8: ("betas_diverse_688", ["al-random-688-first-1sess-s0"]),
    9: ("betas_reldiv_688", ["al-random-688-first-1sess-s0"]),
    10: ("animal_betas_reliable_700", ["cat-animal-only-700-first-s0"]),
    11: ("animal_betas_diverse_700", ["cat-animal-only-700-first-s0"]),
    12: ("animal_betas_reldiv_700", ["cat-animal-only-700-first-s0"]),
    13: ("animal_hardest_700", ["cat-animal-only-700-first-s0"]),
    14: ("animal_mix75_700", ["cat-animal-only-700-first-s0"]),
}
PREP = {5: "score-pool", 13: "score-pool", **{r: "score-betas" for r in range(7, 13)}}
CONFIG, CONTROLS = PLAN[RUN]
X = f"--config configs/{CONFIG}.yaml"
print(f"run {RUN}: {CONFIG}  ->  {X}")
!python -m mindeye_lora.cli check $X
""")
code("""
# prepare (only runs 5, 7-13; done once, shared)
if RUN in PREP:
    STEP = PREP[RUN]
    !python -m mindeye_lora.cli $STEP $X
else:
    print("nothing to prepare for this run")
""")
code("""
!python -m mindeye_lora.cli assets $X
!python -m mindeye_lora.cli precompute $X
""")
if LOCAL:
    code("!python -m mindeye_lora.cli train $X --time_budget_min 100000    # no session limit here")
else:
    code("!python -m mindeye_lora.cli train $X --time_budget_min $BUDGET    # L4 ~1.2 h, T4 ~2.5 h")
code("""
!python -m mindeye_lora.cli predict $X       # ~15-20 min
!python -m mindeye_lora.cli evaluate $X
""")
code("""
# compare with session 1, then with its control(s) (run 0 is the baseline itself)
if RUN == 0:
    print("run 0 is the baseline: the other runs are compared with it")
else:
    !python -m mindeye_lora.cli compare-category $X
    for ctrl in CONTROLS:
        !python -m mindeye_lora.cli compare-category $X --baseline_tag {ctrl}
""")
code("""
# reconstruct the animal + variety image sets, all 8 image metrics incl. CLIP (~25 min)
!python -m mindeye_lora.cli recon-sets $X
""")

if not LOCAL:
    md("""
## 3b · Several runs in a row (Colab Pro)

Runs every stage of each run in `QUEUE`, one run after another, in this one cell: prepare
→ assets → precompute → train → predict → evaluate → compare → reconstructions. Finished
stages are skipped, so it is safe to start again after a disconnect. It stops at the
first error, says which run and stage, and leaves everything before it saved.

Keep the browser tab open (Colab Pro has no background execution). ~1.6 h per run on an
L4, ~3.3 h on a T4. Run the Drive-flush cell (end of the notebook) when it is done.
""")
    code("""
QUEUE = [3, 6, 14, 10]          # <- runs to do, in order

import os, subprocess, sys, time
assert "PLAN" in globals() and "BUDGET" in globals(), (
    "run section 0 and the first cell of section 3 first (they define BUDGET and PLAN)")
os.environ["TQDM_MININTERVAL"] = "30"     # progress bars: one line per 30 s, not hundreds

def stage(*args):
    cmd = [sys.executable, "-m", "mindeye_lora.cli", *args]
    print(f"\\n$ {' '.join(cmd[2:])}", flush=True)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait() != 0:
        raise SystemExit(f"stopped: `{' '.join(args[:3])}` failed (exit {p.returncode}); "
                         "everything before it is saved. Fix, then run this cell again.")

t0 = time.time()
for run in QUEUE:
    cfg, controls = PLAN[run]
    C = ["--config", f"configs/{cfg}.yaml"]
    print(f"\\n{'=' * 70}\\nRUN {run}: {cfg}   ({(time.time() - t0) / 3600:.1f} h so far)\\n{'=' * 70}")
    if run in PREP:
        stage(PREP[run], *C)
    for st in ("assets", "precompute"):
        stage(st, *C)
    stage("train", *C, "--time_budget_min", str(BUDGET))
    stage("train", *C, "--time_budget_min", str(BUDGET))   # finishes the rest if it paused
    for st in ("predict", "evaluate"):
        stage(st, *C)
    if run != 0:
        stage("compare-category", *C)
        for ctrl in controls:
            stage("compare-category", *C, "--baseline_tag", ctrl)
    stage("recon-sets", *C)
print(f"\\nall done: {QUEUE} in {(time.time() - t0) / 3600:.1f} h")
""")

md("""
## 4 · All runs in one table

Every finished run against session 1: retrieval on the animal / other / all test images
and the 8 image metrics on the animal and variety sets (`*` = p < 0.05), plus one figure
per image set with every run's reconstructions.""" + ("" if LOCAL else """ Runs 0-2 were finished before
`recon-sets` existed: the first cell adds their reconstructions (GPU, ~15-25 min each,
once).""") + """
""")
if not LOCAL:
    code("""
for c in ["session1_r16", "category_animal", "category_animal_repeats_g0"]:
    !python -m mindeye_lora.cli recon-sets --config configs/{c}.yaml
""")
code("""
!python -m mindeye_lora.cli compare-all
from IPython.display import Image, display
for s in ["variety-test-n24", "animal-only-test-n24"]:
    f = f"{W}/results/all_runs/{s}.png"
    if os.path.exists(f):
        display(Image(f))
""")

md("""
## 5 · Optional extras

* All 179 animal test images reconstructed for one run vs session 1 (~1.5 h per run):
  `recon-category $X --skip_clip_metric` (drop the flag to include CLIP).
* The category table of all training images: `categories --config configs/category_animal.yaml`.
""")
code("# !python -m mindeye_lora.cli recon-category $X")

if LOCAL:
    md("""
## At the end: pack the results and upload them from your own computer

`bundle` writes one zip next to the workspace (a few GB): every table and figure, and per
run the trained adapter, scores and reconstruction thumbnails. It checks the zip after
writing it. Copy the zip to your own computer (USB drive or network) and upload it at
drive.google.com → New → File upload. Nothing here ever connects to your Drive.

The full workspace (~120 GB, mostly re-creatable data) stays on this PC; keep it until the
upload is done.
""")
    code("!python -m mindeye_lora.cli bundle")
else:
    md("""
## End of every session: make sure everything reached Drive

Drive saves in the background; if the runtime stops first, big files (predictions,
reconstructions) are cut short. This waits for every upload, then disconnects Drive.
""")
    code("""
from google.colab import drive
drive.flush_and_unmount()
print("Drive upload finished")
""")

meta = {"kernelspec": {"name": "python3", "display_name": "Python 3"},
        "language_info": {"name": "python"}}
if not LOCAL:
    meta.update({"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"}})
nb = {"cells": cells, "metadata": meta, "nbformat": 4, "nbformat_minor": 0}
out = ("notebooks/MindEye2_category_local.ipynb" if LOCAL
       else "notebooks/MindEye2_category_Colab.ipynb")
open(out, "w").write(json.dumps(nb, indent=1, ensure_ascii=True) + "\n")
print(out, len(cells), "cells")
