# Implementation guide

How to run this experiment from nothing, and how to change it. Written for Google Colab,
but nothing here is Colab-specific except the Drive paths.

- [1. What you need](#1-what-you-need)
- [2. First run](#2-first-run)
- [3. What each stage does](#3-what-each-stage-does)
- [4. Changing the experiment](#4-changing-the-experiment)
- [5. Adding a new adaptation method](#5-adding-a-new-adaptation-method)
- [6. Running on your own hardware](#6-running-on-your-own-hardware)
- [7. When something breaks](#7-when-something-breaks)

---

## 1. What you need

**A GPU with at least 12 GB.** A T4 is enough for the main experiment. 24 GB is needed
for `configs/paper_scale.yaml`; `cli assets` refuses to start if the GPU is too small,
before wasting a ~10 GB download.

**About 12 GB of persistent storage** for the data caches, the pretrained checkpoint and
the run outputs. Add ~9 GB if you want the SDXL decoder.

**Agreement to the NSD terms.** The data is distributed under the
[Natural Scenes Dataset terms and conditions](https://cvnlab.slite.page/p/IB6BSeW_7o/Terms-and-Conditions);
read and accept them before downloading anything.

No account or token is required — everything is fetched from public HuggingFace repos.

---

## 2. First run

```bash
git clone https://github.com/<you>/mindeye2-lora.git
cd mindeye2-lora
bash setup/colab_setup.sh
pip install bitsandbytes            # needed for optimizer: adamw8bit
```

Then, from Python or the shell:

```bash
python -m mindeye_lora.cli run-all --config configs/smoke.yaml
```

That runs the whole pipeline with three arms for ten epochs — about 30 minutes — and
exists to surface configuration problems before you commit hours. Nothing it downloads is
wasted; the assets and CLIP cache are reused by the real run.

When it finishes and `results/reports/REPORT.html` renders, switch to the experiment:

```bash
python -m mindeye_lora.cli run-all --config configs/main.yaml
```

6 arms × 3 seeds × 150 epochs. Roughly 44 hours on a T4, 10 on an A100. Every stage
checkpoints, so re-running the same command after an interruption resumes rather than
restarting. `cli status` shows where you are.

Generated images are a separate step, because the decoder is an 18 GB download and
~45 s/image:

```bash
python -m mindeye_lora.cli recon --config configs/main.yaml \
    --decoder sdxl_unclip --arm frozen lora_r16 full --n_images 32
python -m mindeye_lora.cli evaluate --config configs/main.yaml --force
python -m mindeye_lora.cli report   --config configs/main.yaml
```

---

## 3. What each stage does

| stage | what it produces | cost |
|---|---|---|
| `assets` | voxel, image and behaviour caches; slimmed pretrained checkpoint | ~20 min once |
| `verify` | confirms the pretrained weights load onto the constructed model | seconds |
| `precompute` | CLIP ViT-bigG/14 token embeddings for every stimulus | ~5 min once |
| `train` | one adapted model per (arm, seed) | the bulk |
| `predict` | test-set CLIP embeddings per run, streamed to disk | ~13 min/arm |
| `recon` | retrieval panel, or generated images with `--decoder sdxl_unclip` | seconds, or ~45 s/image |
| `evaluate` | per-image metrics | ~1 min/arm |
| `compare` | paired statistics | seconds |
| `report` | figures, `REPORT.md`, `REPORT.html` | seconds |

Two of these are worth understanding before you change anything.

**`assets` never downloads the full dataset.** The HuggingFace repo is ~215 GB. A
one-session experiment touches under 2,000 images, so `RemoteH5` opens the 22 GB image
file over HTTPS with fsspec and pulls only the rows it needs — a few hundred MB. Same for
the betas. Transient CDN failures are retried with backoff and the fetch resumes per
256-row chunk.

**`verify` is the guard rail.** It builds the model, loads the shared-subject checkpoint,
and raises if any non-ridge parameter has no pretrained value. Without that check, an
architecture mismatch would silently train from scratch while the report called it
fine-tuning. Run it whenever you change the model code.

---

## 4. Changing the experiment

Almost everything lives in the config. Copy `configs/main.yaml` and edit.

**Different subject or more data.** `subj: 2` and `num_sessions: 4`. The asset stage
re-slices automatically; the pretrained checkpoint is per-held-out-subject, so
`pretrain: multisubject_4096` resolves to `final_multisubject_subj02` for subject 2. Note
`multisubject_1024` exists only for subject 1.

**Different ranks.** Add or edit arms:

```yaml
  - name: lora_r8
    mode: lora
    lora_r: 8
    lora_alpha: 16
    lr: 1.0e-3
    label: "LoRA r=8"
```

Keep `lora_alpha = 2 × lora_r` unless you are deliberately testing the scaling, since
the effective update is scaled by `alpha / r`.

**Where LoRA is applied.** `lora_targets` is a list of regexes matched against the
fully-qualified module path of every `nn.Linear`:

```yaml
    lora_targets: ["^backbone\\."]              # backbone only, prior frozen
    lora_targets: ["^diffusion_prior\\."]       # prior only, backbone frozen
```

`cli verify --tree` prints every Linear layer so you can target precisely. `apply_lora`
raises if a regex matches nothing, rather than silently adapting an empty set.

**Fewer runs.** `seeds: [0, 1]` and a shorter `arms` list. Seeds are the outer loop, so
all arms complete at seed 0 before seed 1 begins — a truncated sweep still gives you a
complete, interpretable result at one seed.

**Memory.** Keep `batch_size × grad_accum = 24` so every arm trains on the same effective
batch. If an arm OOMs, the preflight error names a pair that fits.

**Category labels (groundwork for the category experiment).**

```bash
python -m mindeye_lora.cli categories --config configs/main.yaml
```

This labels every NSD image with one of COCO's 12 supercategories (person, vehicle,
outdoor, animal, accessory, sports, kitchen, food, furniture, electronic, appliance,
indoor), using COCO's human object annotations, then picks the category to train on. It
trains nothing and is not part of `run-all`.

- **Sources.** NSD's `nsd_stim_info_merged.csv` maps each NSD image to its COCO photo and
  to the square crop NSD showed; COCO's `annotations_trainval2017.zip` (241 MB, deleted
  once a ~1 MB table has been built) lists every annotated object. Parsing the larger
  annotation file needs a few GB of RAM for about a minute.
- **What counts as seen.** An object counts only if at least half of its bounding box
  survives NSD's crop and it covers at least 0.5% of the cropped image, the two
  thresholds NSD itself used when choosing the crops.
- **Three rules**, reported side by side because most photos hold several kinds of
  object: `dominant` (the supercategory covering the most visible area, one per image),
  `contains` (any counted object of it) and `only` (it and nothing else). `--rule`
  chooses which one selection uses; the default is `dominant`.
- **Selection.** A category is eligible if the subject saw at least `--n_train` (688)
  *different* images of it across all its sessions and at least `--min_test` (100) test
  images fall in it; the eligible category with the most test images is chosen.
  `--category NAME` overrides the choice.
- **Index check.** Labels are attached through MindEye2's image index, so the command
  first confirms against NSD's own table that every training image was seen by this
  subject and every test image is one of the shared 1,000, and refuses to continue if
  not. It also reports whether MindEye2's trial numbers match NSD's.

**Training on one category (`configs/category_animal.yaml`).** The `train_set` block in
a config replaces "the first N sessions" with a chosen list of trials: `n_images`
different images of one category (under one rule), drawn at random with a fixed
`selection_seed` from every session, each used once at its first viewing. Run the
stages one at a time (`assets`, `precompute`, `train`, `predict`, `evaluate`); `assets`
writes `data/subj01_<tag>_selection.json`, listing exactly which images and trials were
chosen. Everything is named with the training set's tag (e.g.
`cat-animal-only-700-first-s0`): data files, runs, and `results/<tag>/`. Session-based
configs keep their original names and `results/` folder, so existing runs are reused and
never overwritten.

**Comparing with the session-1 run (`cli compare-category`).** Pairs the category
run with the session-1 run of the same arm and seed, image by image, and reports the
paper's paired statistics on the category's test images (the primary comparison, fixed
in advance), the other test images and all of them. It adds one view: two-way
identification re-scored among the category's test images only, i.e. telling an animal
from other animals rather than from mostly non-animals. Output goes to
`results/<tag>/category_comparison.json`.

**Reconstructions of the category images (`cli recon-category`).** Decodes the
category's test images from both runs with the SDXL unCLIP decoder (~30 s per image
measured on a T4, so ~1.5 h per run for 179 images; resumable), scores them with the paper's eight image metrics, compares the runs
pairwise and draws ground truth, session-1 and category-trained side by side
(`results/<tag>/figures/category_reconstructions.png`). `--n_images N` decodes a fixed
random subset instead of all of them.

**Repeats: fewer images, all 3 viewings (`configs/category_animal_repeats_g0.yaml`, `_g1`).**
`viewing: all` trains on every viewing of each image; `subset_of: 700` draws the images
from the 700 of the first animal run (same category, rule and seed), and `subset_index`
picks one of several groups that never share an image. Groups 0 and 1 are 229 images
x 3 viewings = 687 trials each, the same count as one session. Compare a group with the
700-image run (`compare-category --baseline_tag cat-animal-only-700-first-s0`) to see
the effect of repeats alone, and the two groups with each other to see how much depends
on which images were picked. Reconstruction files are named by the test images they
hold, so baselines that were already decoded are reused.

**Balanced (`configs/balanced_688.yaml`, `kind: balanced`).** 688 different images
(session 1's trial count), about equal numbers from each of the 12 supercategories,
counting each image under its dominant category so the groups never overlap. A category
with too few images gives all it has and the rest is shared out (`balanced_quota`).
`category`/`rule` do not affect the selection; they name the test images reported
separately (the 179 animal-only ones), so `compare-category` lines it up with the animal
runs and with session 1. Tag: `bal-dominant-688-first-s0`; `assets` logs the images per
category.

**Active learning (`configs/active_hard_688.yaml`, `_random_688`; `kind: active`).**
`score-pool` runs an already fine-tuned model (the session-1 LoRA run) over every
training image seen 3 times (~9,000; betas averaged per image and z-scored with the
scorer's own training statistics), and records per image where the true image ranks
among ~1,000 when the prediction is compared with all their CLIP targets, plus the
cosine. CLIP targets are computed per chunk on the GPU and discarded; only the scores are
kept (`data/subj01_pool_scores_1sess.npz`, saved after every chunk, resumable). `assets`
with `strategy: hardest` then takes the 688 lowest-ranked images (first viewing) and a
fresh model is trained on them like any other run; `strategy: random` draws 688 from the
same pool as the control. `score-pool --max_images 600` is a quick test, saved
separately and never used for selection.

**Choosing betas (`kind: betas`; `configs/betas_*_688.yaml`, `animal_betas_*_700.yaml`).**
`score-betas` (CPU) reads every beta of every training image seen 3 times, z-scores each
voxel over all of them, and saves per beta its reliability (correlation with the mean of
the image's other two betas) and 256 principal-component scores
(`data/subj01_beta_scores.npz`). Strategies, always one beta per image: `reliable` (the
images whose best beta is most reliable), `diverse` (k-means into n groups; the beta
nearest each centre, which covers the space without favouring noisy outliers the way
farthest-point selection does), `reldiv` (diverse among betas at or above the median
reliability; in a small pool the cut is lowered just enough that n images keep a beta:
the 969 animal images for 700 leave only 682 at the median, so `animal_betas_reldiv_700`
uses the 700 images with the most reliable best beta, the same images as
`animal_betas_reliable_700`, and differs from it only in which beta of each is used).
`smoke-select --full` builds every training set at its real size to catch such cases.
`within_category: true` restricts the pool to one category; the same flag
works for `kind: active` (`animal_hardest_700`).

**Mixed (`kind: mixed`, `configs/animal_mix75_700.yaml`).** `fraction` of the images from
the category (random), the rest spread evenly over the other categories by dominant
object, never an image that contains the category.

**All runs (`recon-sets`, `compare-all`; allruns.py).** Two fixed test-image sets, the
same for every run: `animal` (24 of the 179 animal-only test images, the subset
`recon-category --n_images 24` uses) and `variety` (24 spread evenly over the 12
categories). `recon-sets` decodes them for one run, reusing any saved reconstructions that
contain them, and saves per-image metrics (all 8; CLIP computed on 224 px copies so the
full-size images are not held while its tower loads, which is what used to exhaust
Colab's RAM) and 128 px thumbnails. `compare-all` reads every finished run (runs 0-14 in
`RUNS`) and prints retrieval (animal / other / all test images) and image metrics, each
against session 1 with a paired t-test, plus one figure per set.

**Smoke test (`configs/smoke_repeats.yaml`).** Group 0 shrunk to 24 images x 3 viewings
and 3 epochs, under its own tag; runs every stage of step 4 in ~20-30 min on a T4 to find
bugs before the 3-hour run (run it like any config; the clean-up cell of notebook section 2 deletes its files). Its
numbers mean nothing.

**Reuse across training sets.** Every training set shares the 1,000 test images and their
3,000 trials. `assets` copies brain data and images another training set already fetched
(checking a few copied rows against the source, else fetching everything), and
`precompute` copies CLIP targets when every image is already embedded (checking that the
stored images match). Nothing is reused otherwise; `--force` recomputes.

**Checks skip what is already done.** `recon-category` only asks for a GPU while there is
still something to decode or score: with every reconstruction and metric saved, it prints
the table and draws the figure on a CPU runtime.

**Checks before long stages (`cli check`).** Reports, for the next unfinished stage (or
`--stage`), whether the workspace is persistent and writable, the disk, GPU memory and
RAM are enough, packages import, and every input file is present, complete and the
right size, each with a fix. `precompute`, `train`, `predict` and `recon-category` run
the same checks first and stop before starting on any FAIL (`--skip_check` overrides).

Counting images across sessions needs the subject's whole trial history, which
`categories` builds first (also available on its own as `cli trials`): every session's
behaviour table (~9 MB each, ~350 MB for subj01's 40 sessions), grouped by image. Any
image that also appears in the test shard is dropped and reported; MindEye2's split
should make that count zero.

---

## 5. Adding a new adaptation method

The comparison is designed so that arms differ **only** in which parameters carry
gradients. To add a method, that is the only thing you should change.

1. Add a branch to `lora.set_trainable`:

   ```python
   elif mode == "my_method":
       unfreeze_named(lambda n, p: <your predicate>)
   ```

2. If it needs new modules, inject them in `train.build_arm_model` before
   `set_trainable` is called, the way `apply_lora` does.

3. Add the arm to your config with `mode: my_method`.

Two invariants to preserve. The **ridge layer is always fully trained** — it is randomly
initialised for a held-out subject, so there is no pretrained weight for a constrained
update to be constrained relative to; `always_trainable` handles this and you should not
override it. And any new module must be **zero-initialised at the output**, so the model
at step 0 is numerically identical to the pretrained one. `tests/test_lora.py::
test_zero_init_is_identity` checks this for LoRA; write the equivalent for your method.

---

## 6. Running on your own hardware

Nothing depends on Colab except the default paths. On a local PC with an NVIDIA GPU of
at least ~12-16 GB (Linux, or WSL2 on Windows), use
`notebooks/MindEye2_category_local.ipynb`. It computes everything from scratch, run 0
(the session-1 baseline, `configs/session1_r16.yaml`) included, and never connects to
Google Drive:

```bash
# 1. PyTorch + torchvision with CUDA, from https://pytorch.org/get-started/locally/
# 2. where things go
export MINDEYE_LORA_ROOT=~/mindeye2_lora          # the workspace: fast local disk
export MINDEYE_LORA_CACHE=~/.cache/mindeye_lora   # model weights, 23 GB image file, pip
# 3. packages (never touches torch)
bash setup/local_setup.sh
# 4. run 0 first, then the others, e.g.
python -m mindeye_lora.cli train --config configs/session1_r16.yaml --time_budget_min 100000
# 5. at the end: one zip of every result, to upload from another computer
python -m mindeye_lora.cli bundle
```

`bundle` packs the tables, figures, trained adapters, per-image scores, selections and
reconstruction thumbnails (a few GB) and verifies the zip; the re-creatable bulk (data
arrays, CLIP targets, predictions) stays on the PC. No time budget is needed off Colab,
hence `--time_budget_min 100000`; training still saves checkpoints and resumes.
`MINDEYE_LORA_CACHE` keeps model caches and score-pool's 23 GB image file out of the
workspace. `setup/drive_sync.sh` (rclone) is there if you ever do want the PC to sync
with Google Drive directly.

On a machine with 24 GB or more, `configs/paper_scale.yaml` runs the same comparison at
`hidden_dim=4096` (~2.1B parameters), where the memory and checkpoint-size differences
between LoRA and full fine-tuning are far larger.

---

## 7. When something breaks

| symptom | cause and fix |
|---|---|
| `Refusing to run: the 'pretrained' baseline would be fake` | upstream's architecture no longer matches the checkpoint. Do not work around it; pin a revision with `--upstream_ref=<sha>` |
| `LoRA targeting matched zero Linear layers` | upstream attribute names changed; `cli verify --tree` lists them |
| "session crashed after using all available RAM" | system RAM, not GPU. Try `--num_workers 0` |
| CUDA OOM | apply the `batch_size`/`grad_accum` pair from the error, then **restart the process** — a CUDA OOM is sticky, the traceback pins the failed model |
| `needs roughly 24 GB of VRAM` | use `configs/main.yaml` |
| missing module | re-run `setup/colab_setup.sh`; it resolves dependencies by following the import chain |
| a metric is `nan` | check `seed_variability` in the report — an arm whose seeds disagree wildly usually has a corrupt prediction store |

**Nothing needs deleting after a crash.** Checkpoints are fsynced, verified on read and
kept in two generations; a corrupt one falls back to its backup, and if both are bad they
are removed and that stage restarts. Prediction stores are shape-checked before being
trusted as complete — a truncated store is detected and recomputed rather than silently
reused. That last check exists because it happened: a truncated store scored an arm below
chance and, because that arm is the denominator of every retention ratio, inflated the
apparent headroom thirteen-fold before it was caught.

If you edit anything under `src/`, **restart the Python process**. Copying a file into
place does not reload an already-imported module, and the resulting errors point at line
numbers in the new file while the old code executes.
