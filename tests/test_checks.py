"""Tests for the pre-flight checks (checks.py).

Each test recreates a problem this project actually hit (or would hit on another
machine) and checks it is caught BEFORE a long stage starts. The machine is faked
through `Probes`, so no GPU or Colab is needed.
"""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from mindeye_lora import checks as K

TAG = "cat-animal-only-700-first-s0"


class FakeWorkspace:
    def __init__(self, root):
        self.root = root
        self.paths = {k: root / k for k in ("data", "runs", "assets", "results")}
        for p in self.paths.values():
            p.mkdir(parents=True, exist_ok=True)

    def __getitem__(self, key):
        return self.paths[key]


def cfg(**kw):
    c = SimpleNamespace(subj=1, data_tag=TAG, seeds=[0], arms=[SimpleNamespace(name="lora_r16")],
                        train_set={"category": "animal"}, optimizer="adamw8bit")
    c.train_set_description = lambda: "700 animal images"
    c.__dict__.update(kw)
    return c


def probes(**kw):
    base = dict(in_colab=lambda: False, drive_mounted=lambda: False,
                disk_free_gb=lambda p: 500.0, ram_total_gb=lambda: 64.0,
                gpu_total_gb=lambda: 24.0, can_import=lambda n: (True, ""))
    base.update(kw)
    return K.Probes(**base)


def status(checks, name):
    return next(c for c in checks if c.name == name).status


def write_assets(ws, n_img=5, n_train=4, n_test=6):
    d = ws["data"]
    files = {"images": d / f"subj01_images_{TAG}.npy",
             "image_index": d / f"subj01_coco_idx_{TAG}.npy",
             "voxels": d / f"subj01_voxels_{TAG}.npy",
             "behav_train": d / f"subj01_behav_train_{TAG}.npy",
             "behav_test": d / "subj01_behav_test.npy",
             "pretrain_ckpt": ws["assets"] / "multisubject_1024_subj01_init.pth"}
    np.save(files["images"], np.zeros((n_img, 3, 2, 2), np.float16))
    np.save(files["image_index"], np.arange(n_img))
    np.save(files["voxels"], np.zeros((n_train + n_test, 4), np.float32))
    np.save(files["behav_train"], np.zeros((n_train, 17), np.float32))
    np.save(files["behav_test"], np.zeros((n_test, 17), np.float32))
    with open(files["pretrain_ckpt"], "wb") as fh:          # sparse file > 1 GB
        fh.seek(K.GB + 10)
        fh.write(b"\0")
    meta = {"n_unique_images": n_img, "n_train_trials": n_train, "n_test_trials": n_test,
            "files": {k: str(v) for k, v in files.items()}}
    (d / f"subj01_{TAG}_meta.json").write_text(json.dumps(meta))
    return files


@pytest.fixture
def ws(tmp_path):
    return FakeWorkspace(tmp_path)


# -- storage --------------------------------------------------------------------------
def test_colab_without_drive_is_caught_before_anything_runs(ws):
    c = K.run_checks(ws, cfg(), "assets",
                     probes(in_colab=lambda: True, drive_mounted=lambda: False))
    assert status(c, "workspace") == "fail"
    c = K.run_checks(ws, cfg(), "assets",
                     probes(in_colab=lambda: True, drive_mounted=lambda: False),
                     use_drive=False)
    assert status(c, "workspace") == "warn"


def test_another_machine_uses_its_local_disk(ws):
    c = K.run_checks(ws, cfg(), "assets", probes())
    assert status(c, "workspace") == "ok" and status(c, "workspace writable") == "ok"


def test_decoder_download_needs_disk(ws, monkeypatch):
    monkeypatch.setattr(K, "_predictions_ok", lambda ws, run: True)
    write_assets(ws)
    c = K.run_checks(ws, cfg(), "recon-category", probes(disk_free_gb=lambda p: 10.0))
    assert status(c, "disk space") == "fail"
    (ws["assets"] / "unclip6_fp16_shards").mkdir()
    (ws["assets"] / "unclip6_fp16_shards" / "index.json").write_text("{}")
    c = K.run_checks(ws, cfg(), "recon-category", probes(disk_free_gb=lambda p: 10.0))
    assert status(c, "disk space") == "ok"


# -- hardware and packages ------------------------------------------------------------
@pytest.mark.parametrize("gpu, ok", [(None, False), (7.8, False), (14.6, True), (24.0, True)])
def test_gpu_memory_for_training(ws, gpu, ok):
    write_assets(ws)
    c = K.run_checks(ws, cfg(), "train", probes(gpu_total_gb=lambda: gpu))
    assert status(c, "GPU") == ("ok" if ok else "fail")


def test_colab_ram_warns_about_the_clip_metric(ws, monkeypatch):
    monkeypatch.setattr(K, "_predictions_ok", lambda ws, run: True)
    write_assets(ws)
    c = K.run_checks(ws, cfg(), "recon-category", probes(ram_total_gb=lambda: 12.7))
    assert status(c, "RAM (CLIP metric)") == "warn"
    assert "--skip_clip_metric" in next(x for x in c if x.name == "RAM (CLIP metric)").fix
    c = K.run_checks(ws, cfg(), "recon-category", probes(ram_total_gb=lambda: 12.7),
                     skip_clip_metric=True)
    assert all(x.name != "RAM (CLIP metric)" for x in c)


def test_missing_bitsandbytes_is_caught_before_training(ws):
    write_assets(ws)
    missing = lambda n: (False, "not installed") if n == "bitsandbytes" else (True, "")  # noqa
    c = K.run_checks(ws, cfg(), "train", probes(can_import=missing))
    assert status(c, "package bitsandbytes") == "fail"
    c = K.run_checks(ws, cfg(optimizer="adamw"), "train", probes(can_import=missing))
    assert all(x.name != "package bitsandbytes" for x in c)


# -- inputs ---------------------------------------------------------------------------
def test_missing_assets_stop_training(ws):
    c = K.run_checks(ws, cfg(), "train", probes())
    assert status(c, "assets") == "fail"


def test_a_file_drive_did_not_finish_saving_is_caught(ws):
    files = write_assets(ws)
    np.save(ws["data"] / f"subj01_clip_{TAG}.npy", np.zeros((5, 4, 3), np.float16))
    c = K.run_checks(ws, cfg(), "train", probes())
    assert all(x.status == "ok" for x in c), K.format_checks(c, "train")
    data = files["voxels"].read_bytes()
    files["voxels"].write_bytes(data[: len(data) // 2])            # truncated upload
    c = K.run_checks(ws, cfg(), "train", probes())
    assert status(c, "data voxels") == "fail"


def test_targets_for_other_images_are_caught(ws):
    write_assets(ws, n_img=5)
    np.save(ws["data"] / f"subj01_clip_{TAG}.npy", np.zeros((24, 4, 3), np.float16))
    c = K.run_checks(ws, cfg(), "train", probes())
    assert status(c, "CLIP targets") == "fail"


def test_predict_needs_finished_training(ws):
    write_assets(ws)
    np.save(ws["data"] / f"subj01_clip_{TAG}.npy", np.zeros((5, 4, 3), np.float16))
    run = f"subj01_{TAG}_lora_r16_seed0"
    c = K.run_checks(ws, cfg(), "predict", probes())
    assert status(c, f"trained {run}") == "fail"
    (ws["runs"] / run).mkdir()
    (ws["runs"] / run / "result.json").write_text(json.dumps({"completed": True}))
    c = K.run_checks(ws, cfg(), "predict", probes())
    assert status(c, f"trained {run}") == "ok"
    c = K.run_checks(ws, cfg(seeds=[0, 1]), "predict", probes(), only_runs=[run])
    assert all(x.name != f"trained subj01_{TAG}_lora_r16_seed1" for x in c)


def _save_recon_metrics(ws, tag, ids, metrics, name="recon_metrics_animal-only-test.npz"):
    run_dir = ws["runs"] / f"subj01_{tag}_lora_r16_seed0"
    run_dir.mkdir(parents=True, exist_ok=True)
    np.savez(run_dir / name, image_ids=np.asarray(ids),
             **{m: np.zeros(len(ids)) for m in metrics})


def test_recon_with_everything_saved_needs_no_gpu(ws, monkeypatch):
    # the case that stopped a finished run on a CPU runtime: all decoded and scored
    monkeypatch.setattr(K, "_predictions_ok", lambda ws, run: True)
    write_assets(ws)
    np.save(ws["data"] / "subj01_coco_idx_1sess.npy", np.arange(5))
    ids = [7, 3, 11]
    (ws["data"] / f"subj01_{TAG}_selection.json").write_text(
        json.dumps({"category_test_image_ids": ids}))
    nogpu = probes(gpu_total_gb=lambda: None, ram_total_gb=lambda: 12.7,
                   disk_free_gb=lambda p: 10.0)

    # nothing saved yet: a GPU and the decoder download are required
    c = K.run_checks(ws, cfg(), "recon-category", nogpu, skip_clip_metric=True)
    assert status(c, "GPU") == "fail" and status(c, "disk space") == "fail"
    assert "decode + score" in next(x for x in c if x.name == "work left").detail

    # only one run scored: still needs the GPU
    _save_recon_metrics(ws, TAG, sorted(ids), K.LIGHT_IMAGE_METRICS)
    c = K.run_checks(ws, cfg(), "recon-category", nogpu, skip_clip_metric=True)
    assert status(c, "GPU") == "fail"

    # both runs scored (light metrics): no GPU, no decoder, ready
    _save_recon_metrics(ws, "1sess", sorted(ids), K.LIGHT_IMAGE_METRICS)
    c = K.run_checks(ws, cfg(), "recon-category", nogpu, skip_clip_metric=True)
    assert status(c, "GPU") == "ok" and status(c, "disk space") == "ok"
    assert not any(x.status == "fail" for x in c)

    # ...but the CLIP metric is still to do when it is not skipped
    c = K.run_checks(ws, cfg(), "recon-category", nogpu)
    assert status(c, "GPU") == "fail"
    assert "score clip" in next(x for x in c if x.name == "work left").detail


def test_recon_metrics_of_other_images_do_not_count(ws, monkeypatch):
    monkeypatch.setattr(K, "_predictions_ok", lambda ws, run: True)
    write_assets(ws)
    (ws["data"] / f"subj01_{TAG}_selection.json").write_text(
        json.dumps({"category_test_image_ids": [1, 2, 3]}))
    for t in (TAG, "1sess"):
        _save_recon_metrics(ws, t, [1, 2], K.LIGHT_IMAGE_METRICS)   # a 2-image quick look
    left = K.recon_work_left(ws, cfg(), skip_clip_metric=True)
    assert len(left) == 2
    bad = ws["runs"] / f"subj01_{TAG}_lora_r16_seed0" / "recon_metrics_x.npz"
    bad.write_bytes(b"truncated")                                   # unfinished upload
    assert len(K.recon_work_left(ws, cfg(), skip_clip_metric=True)) == 2


def test_compare_needs_both_runs_scored(ws, monkeypatch):
    monkeypatch.setattr(K, "_predictions_ok", lambda ws, run: True)
    write_assets(ws)
    (ws["data"] / f"subj01_{TAG}_selection.json").write_text("{}")
    np.save(ws["data"] / "subj01_coco_idx_1sess.npy", np.arange(5))
    c = K.run_checks(ws, cfg(), "compare-category", probes())
    assert status(c, "baseline scores") == "fail" and status(c, "this run scores") == "fail"


def test_next_stage_follows_the_pipeline(ws):
    assert K.next_stage(ws, cfg()) == "assets"
    write_assets(ws)
    assert K.next_stage(ws, cfg()) == "precompute"
    np.save(ws["data"] / f"subj01_clip_{TAG}.npy", np.zeros((5, 4, 3), np.float16))
    assert K.next_stage(ws, cfg()) == "train"


# -- output ---------------------------------------------------------------------------
def test_report_says_ready_or_not(ws):
    text = K.format_checks(K.run_checks(ws, cfg(), "assets", probes()), "assets")
    assert "READY for `assets`" in text
    c = K.run_checks(ws, cfg(), "train", probes(gpu_total_gb=lambda: None))
    text = K.format_checks(c, "train")
    assert "NOT READY" in text and "Change runtime type" in text


def test_require_ready_stops_before_starting(ws, monkeypatch):
    monkeypatch.setattr(K, "run_checks",
                        lambda *a, **k: [K.Check("GPU", "fail", "none", "get one")])
    with pytest.raises(SystemExit, match="nothing was changed"):
        K.require_ready(ws, cfg(), "train")
