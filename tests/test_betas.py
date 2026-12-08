"""Choosing betas by the betas themselves, the mixed category set, and their configs."""
import numpy as np
import pytest
import yaml

from mindeye_lora import active as AL
from mindeye_lora import betas as B
from mindeye_lora import checks as K
from mindeye_lora import trainsets as TS

from test_trainsets import object_table, pool


# -- reliability and features -----------------------------------------------------------
def test_reliability_is_high_for_clean_and_low_for_noisy_betas():
    rng = np.random.default_rng(0)
    signal = rng.standard_normal((2, 1, 500)).astype(np.float32)
    x = np.repeat(signal, 3, 1) + 0.1 * rng.standard_normal((2, 3, 500)).astype(np.float32)
    x[1, 2] = rng.standard_normal(500)                     # one pure-noise beta
    r = B.reliability(x)
    assert r.shape == (2, 3)
    assert (r[0] > 0.95).all() and r[1, 2] < 0.2 and r[1, :2].min() > 0.5


def test_pca_finds_the_dominant_directions():
    rng = np.random.default_rng(1)
    latent = rng.standard_normal((400, 3)) * [10, 5, 2]
    x = (latent @ rng.standard_normal((3, 60)) + 0.01 * rng.standard_normal((400, 60)))
    x = (x - x.mean(0)).astype(np.float32)
    scores, var = B.pca_features(x, k=3)
    assert scores.shape == (400, 3) and var.sum() > 0.99 and var[0] > var[1] > var[2]


# -- selection --------------------------------------------------------------------------
def fake_scores(n_img=40, d=4, seed=0):
    rng = np.random.default_rng(seed)
    return {"image_ids": np.arange(100, 100 + n_img),
            "global_trials": np.arange(n_img * 3).reshape(n_img, 3),
            "reliability": rng.uniform(0, 1, (n_img, 3)).astype(np.float32),
            "features": rng.standard_normal((n_img, 3, d)).astype(np.float32)}


def test_reliable_takes_each_images_best_beta_from_the_best_images():
    s = fake_scores()
    allowed = np.ones(40, dtype=bool)
    rows, views = B.select_reliable(s["reliability"], allowed, 5)
    best = s["reliability"].max(1)
    assert set(rows) == set(np.argsort(-best)[:5])
    assert (views == s["reliability"][rows].argmax(1)).all()


@pytest.mark.parametrize("strategy", B.STRATEGIES)
def test_every_strategy_gives_n_different_images_from_the_allowed_pool(strategy):
    s = fake_scores()
    allowed = np.zeros(40, dtype=bool)
    allowed[::2] = True                                     # 20 allowed images
    ids, gtr, info = B.select_betas(s, strategy, allowed, 8, seed=0)
    assert len(ids) == len(set(ids)) == 8
    assert set(ids - 100) <= set(np.flatnonzero(allowed))
    rows = ids - 100
    assert all(g in s["global_trials"][r] for r, g in zip(rows, gtr))   # its own beta
    again = B.select_betas(s, strategy, allowed, 8, seed=0)[0]
    assert np.array_equal(ids, again)                       # deterministic
    with pytest.raises(ValueError):
        B.select_betas(s, strategy, allowed, 21)


def test_diverse_spreads_over_separate_clusters():
    rng = np.random.default_rng(2)
    centres = np.array([[0, 0], [50, 0], [0, 50], [50, 50]], dtype=np.float32)
    feats = (centres.repeat(10, 0)[:, None, :] + rng.standard_normal((40, 3, 2))).astype(np.float32)
    rows, _ = B.select_diverse(feats, np.ones((40, 3), dtype=bool), 4, seed=0)
    assert sorted(rows // 10) == [0, 1, 2, 3]               # one from each cluster


def test_reldiv_only_uses_the_more_reliable_betas():
    s = fake_scores()
    ids, gtr, _ = B.select_betas(s, "reldiv", np.ones(40, dtype=bool), 6)
    med = np.median(s["reliability"])
    flat_rel = s["reliability"].ravel()
    assert all(flat_rel[g] >= med for g in gtr)             # global trial == flat index here


# -- training sets ----------------------------------------------------------------------
def scores_for_pool(p):
    ids = AL.scorable_images(p)
    trials = AL.image_trials(p, ids)
    rng = np.random.default_rng(3)
    return {"image_ids": ids, "global_trials": trials,
            "reliability": rng.uniform(0, 1, trials.shape).astype(np.float32),
            "features": rng.standard_normal((*trials.shape, 4)).astype(np.float32)}


@pytest.mark.parametrize("within", [False, True])
def test_betas_training_set_uses_the_chosen_beta_not_the_first_viewing(within):
    p, t = pool(), object_table()
    s = scores_for_pool(p)
    spec = TS.TrainSetSpec(kind="betas", strategy="reliable", n_images=6, within_category=within)
    behav, info = TS.select_category_trials(p, t, spec, scores=s)
    gtr = behav[:, 5].astype(int)
    rows = np.searchsorted(s["image_ids"], behav[:, 0].astype(int))
    assert all(g in s["global_trials"][r] for r, g in zip(rows, gtr))
    assert len(set(behav[:, 0])) == 6
    if within:                                              # animal-only: images 0-19
        assert (behav[:, 0] < 20).all()
        assert spec.tag == "bt-reliable-6-s0-inanimalonly"
    else:
        assert spec.tag == "bt-reliable-6-s0"
    with pytest.raises(ValueError, match="score-betas"):
        TS.select_category_trials(p, t, spec, scores=None)


def test_active_hardest_within_the_category():
    p, t = pool(), object_table()
    ids = AL.scorable_images(p)
    rp = np.linspace(0, 1, len(ids)).astype(np.float32)[::-1]   # higher ids = harder
    s = {"image_ids": ids, "rank_pct": rp, "cos": np.zeros(len(ids), np.float32),
         "scorer_run": "x"}
    spec = TS.TrainSetSpec(kind="active", strategy="hardest", n_images=4, within_category=True)
    behav, _ = TS.select_category_trials(p, t, spec, scores=s)
    chosen = sorted(behav[:, 0].astype(int))
    assert chosen == [16, 17, 18, 19]                       # hardest among animal-only
    assert spec.tag.endswith("-inanimalonly")


def test_mixed_three_quarters_category_rest_without_it():
    p, t = pool(), object_table()
    spec = TS.TrainSetSpec(kind="mixed", category="animal", rule="only", n_images=12,
                           fraction=0.75)
    behav, info = TS.select_category_trials(p, t, spec)
    chosen = behav[:, 0].astype(int)
    animal_only = chosen < 20
    assert animal_only.sum() == 9 and len(set(chosen)) == 12
    assert ((chosen >= 30) & (chosen < 40))[~animal_only].all()   # no animal in the rest
    assert info["images_in_category"] == 9
    assert spec.tag == "mix-animal-only-75-12-first-s0"


@pytest.mark.parametrize("bad", [
    {"kind": "betas"},                                      # needs a strategy
    {"kind": "betas", "strategy": "hardest"},
    {"kind": "category", "within_category": True},
    {"kind": "mixed", "fraction": 1.0},
])
def test_bad_specs(bad):
    with pytest.raises(ValueError):
        TS.TrainSetSpec.from_dict(bad)


# -- configs and checks -----------------------------------------------------------------
NEW = {"betas_reliable_688": "bt-reliable-688-s0", "betas_diverse_688": "bt-diverse-688-s0",
       "betas_reldiv_688": "bt-reldiv-688-s0",
       "animal_betas_reliable_700": "bt-reliable-700-s0-inanimalonly",
       "animal_betas_diverse_700": "bt-diverse-700-s0-inanimalonly",
       "animal_betas_reldiv_700": "bt-reldiv-700-s0-inanimalonly",
       "animal_hardest_700": "al-hardest-700-first-1sess-s0-inanimalonly",
       "animal_mix75_700": "mix-animal-only-75-700-first-s0"}


@pytest.mark.parametrize("name, tag", NEW.items())
def test_new_configs_change_only_the_train_set(name, tag):
    a = yaml.safe_load(open(f"configs/{name}.yaml"))
    b = yaml.safe_load(open("configs/balanced_688.yaml"))
    assert TS.TrainSetSpec.from_dict(a["train_set"]).tag == tag
    for d in (a, b):
        d.pop("train_set")
        for arm in d["arms"]:
            arm.pop("label", None)
    assert a == b


def test_all_tags_are_unique():
    import glob

    tags = [TS.TrainSetSpec.from_dict(yaml.safe_load(open(f))["train_set"]).tag
            for f in glob.glob("configs/*.yaml") if "train_set" in yaml.safe_load(open(f))]
    assert len(tags) == len(set(tags))


def test_betas_configs_wait_for_score_betas(tmp_path):
    ws = {k: tmp_path / k for k in ("data", "runs", "assets")}
    for v in ws.values():
        v.mkdir()

    class Cfg:
        subj = 1
        data_tag = "bt-reliable-688-s0"
        train_set = {"kind": "betas", "strategy": "reliable"}

        def train_set_description(self):
            return "betas"

    cfg = Cfg()
    assert K.next_stage(ws, cfg) == "score-betas"
    s = fake_scores()
    np.savez(B.beta_scores_path(ws, 1), **s)
    assert K.next_stage(ws, cfg) == "assets"
    assert not [c for c in K._input_checks(ws, cfg, "assets", "1sess") if c.status == "fail"]


# -- smoke test helpers -----------------------------------------------------------------
def test_smoke_checker_accepts_good_and_catches_bad_selections():
    from mindeye_lora import smoke as S

    p, t = pool(), object_table()
    spec = TS.TrainSetSpec(kind="mixed", category="animal", rule="only", n_images=12)
    behav, info = TS.select_category_trials(p, t, spec)
    assert S.check_selection(p, t, spec, behav, info) == []
    wrong = behav.copy()
    wrong[0, 0] = wrong[1, 0]                                 # trial listed with wrong image
    assert any("did not show" in m or "different images" in m
               for m in S.check_selection(p, t, spec, wrong, info))
    test_img = behav.copy()
    test_img[0, 5] = 90000                                    # a test trial
    assert any("not training trials" in m for m in S.check_selection(p, t, spec, test_img, info))


def test_subpool_keeps_whole_images():
    from mindeye_lora import smoke as S

    p = pool()
    keep = p.image_ids[::3]
    sub = S._subpool(p, keep)
    assert np.array_equal(sub.image_ids, np.sort(keep))
    for img in sub.image_ids[:5]:
        assert np.array_equal(np.sort(sub.global_trials[sub.trials_of(int(img))]),
                              np.sort(p.global_trials[p.trials_of(int(img))]))


def test_smoke_config_lists_exist_and_smoke_betas_is_tiny():
    from mindeye_lora import smoke as S

    for name in S.EXPERIMENT_CONFIGS:
        yaml.safe_load(open(f"configs/{name}.yaml"))
    sm = yaml.safe_load(open("configs/smoke_betas.yaml"))
    spec = TS.TrainSetSpec.from_dict(sm["train_set"])
    assert spec.tag == "bt-reldiv-24-s0-inanimalonly" and sm["epochs"] == 3


# -- all runs: image sets, registry, table -----------------------------------------------
def test_animal_and_variety_sets():
    from mindeye_lora import allruns as R

    t = object_table()
    test_ids = np.array([5, 6, 25, 35, 41, 2, 33])
    animal = R.animal_test_ids(t, test_ids)
    assert animal.tolist() == [2, 5, 6]                      # animal-only test images
    assert R.animal_set(animal, 2).tolist() == np.sort(
        np.random.default_rng(0).choice(animal, size=2, replace=False)).tolist()
    assert R.animal_set(animal, 10).tolist() == [2, 5, 6]    # n >= all: all of them
    v = R.variety_set(t, test_ids, 4)
    dominant = TS.memberships(t)["dominant"][v]
    assert len(v) == 4 and dominant[:, 0].sum() == 2 and dominant[:, 1].sum() == 2


def test_every_registered_run_has_a_config_with_the_same_lora():
    from mindeye_lora import allruns as R

    runs = R.registered_runs()
    assert [n for n, _, _ in runs] == list(range(15))
    for _, _, path in runs:
        d = yaml.safe_load(open(path))
        assert any(a["name"] == R.ARM and a.get("lora_r") == 16 for a in d["arms"])


def test_format_compare_all_and_figure(tmp_path):
    from mindeye_lora import allruns as R

    res = {"retrieval": [
        {"number": 0, "label": "session-1", "animal_two_way_clip": 0.98,
         "other_two_way_clip": 0.97, "all_two_way_clip": 0.97, "all_cosine": 0.35},
        {"number": 1, "label": "animal 700x1", "animal_two_way_clip": 0.99,
         "animal_two_way_clip_diff": 0.01, "animal_two_way_clip_p": 0.001,
         "other_two_way_clip": 0.85, "all_two_way_clip": 0.87, "all_cosine": 0.33}],
        "recon": [{"number": 1, "label": "animal 700x1", "set": "variety-test-n2",
                   "clip": 0.7, "clip_diff": 0.05, "clip_p": 0.2}],
        "figures": {}}
    text = R.format_compare_all(res)
    assert "animal 700x1" in text and "(+0.0100)*" in text and "variety-test-n2" in text
    thumbs = []
    for k in range(2):
        f = tmp_path / f"t{k}.npz"
        np.savez(f, image_ids=np.arange(3), gt=np.zeros((3, 8, 8, 3), np.uint8),
                 recons=np.full((3, 8, 8, 3), 100 * k, np.uint8))
        thumbs.append({"number": k, "label": f"run {k}", "thumbs": {"v": f}})
    out = R.figure_sets(thumbs, "v", tmp_path / "v.png")
    assert out.exists() and out.stat().st_size > 1000


def test_runs_status_on_an_empty_workspace(tmp_path):
    from mindeye_lora import allruns as R

    ws = {k: tmp_path / k for k in ("data", "runs", "assets")}
    for v in ws.values():
        v.mkdir()
    pytest.importorskip("torch")      # _predictions_ok imports the prediction store
    rows = R.runs_status(ws, R.registered_runs())
    assert len(rows) == 15 and not any(r["trained"] for r in rows)
    assert "next" in R.format_status(rows)


def test_bundle_takes_results_and_small_run_files_only(tmp_path):
    import zipfile

    from mindeye_lora import bundle as BU

    root = tmp_path / "mindeye2_lora"
    files = {
        "results/all_runs/variety-test-n24.png": True,
        "results/cat-x/category_comparison.json": True,
        "runs/subj01_1sess_lora_r16_seed0/adapter.pt": True,
        "runs/subj01_1sess_lora_r16_seed0/result.json": True,
        "runs/subj01_1sess_lora_r16_seed0/per_sample_metrics.npz": True,
        "runs/subj01_1sess_lora_r16_seed0/recon_metrics_variety-test-n24.npz": True,
        "runs/subj01_1sess_lora_r16_seed0/recon_thumbs_variety-test-n24.npz": True,
        "runs/subj01_1sess_lora_r16_seed0/predictions/target.npy": False,
        "runs/subj01_1sess_lora_r16_seed0/reconstructions_variety-test-n24.pt": False,
        "runs/subj01_1sess_lora_r16_seed0/state.pt": False,
        "data/subj01_cat-x_selection.json": True,
        "data/subj01_beta_scores.npz": True,
        "data/subj01_clip_1sess.npy": False,
        "data/subj01_voxels_1sess.npy": False,
        "cache/huggingface/x.bin": False,
        "results/x.tmp": False,
    }
    for rel in files:
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x" * 10)
    out, n = BU.make_bundle(root, tmp_path / "b.zip")
    names = {x.split("/", 1)[1] for x in zipfile.ZipFile(out).namelist()}
    assert names == {k for k, v in files.items() if v} and n == len(names)


def test_run0_config_is_mains_r16_arm():
    main = yaml.safe_load(open("configs/main.yaml"))
    s1 = yaml.safe_load(open("configs/session1_r16.yaml"))
    r16 = [a for a in main.pop("arms") if a["name"] == "lora_r16"]
    assert s1.pop("arms") == r16 and s1["seeds"] == [0]
    main["seeds"] = [0]
    assert s1 == main


def test_reldiv_lowers_the_cut_when_the_pool_is_small():
    # The animal case: 969 images for 700 -> the median keeps ~682 images, too few.
    rng = np.random.default_rng(7)
    n_img, n = 969, 700
    s = {"image_ids": np.arange(n_img) + 100,
         "global_trials": np.arange(n_img * 3).reshape(n_img, 3),
         "reliability": rng.uniform(0, 1, (n_img, 3)).astype(np.float32),
         "features": rng.standard_normal((n_img, 3, 8)).astype(np.float32)}
    # make many images' betas all fall below the median
    s["reliability"][:300] *= 0.3
    allowed = np.ones(n_img, dtype=bool)
    med = float(np.median(s["reliability"]))
    assert (s["reliability"].max(1) >= med).sum() < n          # the old cut would fail
    thr, relaxed = B.reldiv_threshold(s["reliability"], allowed, n)
    assert relaxed and thr < med
    ids, gtr, info = B.select_betas(s, "reldiv", allowed, n)
    assert len(np.unique(ids)) == n and info["reldiv_threshold_relaxed"]
    flat = s["reliability"].ravel()
    assert all(flat[g] >= thr for g in gtr)


def test_reldiv_keeps_the_median_when_the_pool_is_large():
    s = fake_scores()
    thr, relaxed = B.reldiv_threshold(s["reliability"], np.ones(40, dtype=bool), 6)
    assert not relaxed and thr == pytest.approx(float(np.median(s["reliability"])))
