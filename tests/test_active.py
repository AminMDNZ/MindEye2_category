"""Active learning: pool, ranks, selection, score files, checks. Torch-free parts only;
the GPU scoring loop runs on Colab (`score-pool --max_images 600` is its quick test)."""
import numpy as np
import pytest

from mindeye_lora import active as AL
from mindeye_lora import checks as K
from mindeye_lora import trainsets as TS

from test_trainsets import TEST_IDS, object_table, pool


class WS(dict):
    pass


@pytest.fixture
def ws(tmp_path):
    w = WS(data=tmp_path / "data", runs=tmp_path / "runs", assets=tmp_path / "assets")
    for p in w.values():
        p.mkdir()
    return w


# -- pool and ranks ---------------------------------------------------------------------
def test_scorable_images_are_the_non_test_images_seen_three_times():
    p = pool()
    ids = AL.scorable_images(p)
    assert len(ids) == 50 - len(TEST_IDS) and not set(ids) & set(TEST_IDS)
    trials = AL.image_trials(p, ids)
    assert trials.shape == (len(ids), 3) and len(np.unique(trials)) == trials.size


def test_chunks_cover_everything_once_and_are_similar_in_size():
    parts = AL.chunks(np.arange(2600), 1000, seed=0)
    assert sorted(np.concatenate(parts).tolist()) == list(range(2600))
    assert [len(c) for c in parts] == [867, 867, 866]           # not 1000, 1000, 600
    assert all(np.array_equal(a, b) for a, b in zip(parts, AL.chunks(np.arange(2600), 1000, 0)))
    assert [len(c) for c in AL.chunks(np.arange(8950), 1000, 0)] == [995] * 4 + [994] * 5


def test_rank_percentiles():
    sims = np.array([[0.9, 0.1, 0.2],      # true ranked first      -> 1
                     [0.5, 0.3, 0.4],      # true ranked last       -> 0
                     [0.1, 0.6, 0.5]])     # one better than true   -> 0.5
    assert AL.rank_percentiles(sims).tolist() == [1.0, 0.0, 0.5]


def test_hardest_takes_lowest_rank_then_lowest_cos():
    ids = np.array([10, 11, 12, 13])
    rp = np.array([0.5, 0.1, 0.1, 0.9])
    cs = np.array([0.0, 0.3, 0.2, 0.0])
    assert AL.hardest(ids, rp, cs, 2).tolist() == [11, 12]
    assert AL.hardest(ids, rp, cs, 1).tolist() == [12]          # tie -> lower cos


def test_averaged_rows_reads_blocks_correctly(tmp_path):
    h5py = pytest.importorskip("h5py")
    data = np.arange(50 * 4, dtype=np.float32).reshape(50, 4)
    f = tmp_path / "b.h5"
    with h5py.File(f, "w") as h:
        h["betas"] = data
    rows = np.array([[0, 10, 49], [3, 3, 7]])
    got = AL.averaged_rows(f, rows, block=8)                    # several blocks
    assert np.allclose(got, data[rows].mean(1))


# -- score files ------------------------------------------------------------------------
def test_scores_round_trip_and_completeness(ws):
    path = AL.scores_path(ws, 1, "1sess")
    AL.save_scores(path, [1, 2], [0.1, 0.9], [0.2, 0.3], [2], "run", 0, 1)
    d = AL.load_scores(path)
    assert not d["complete"] and d["scorer_run"] == "run"
    with pytest.raises(FileNotFoundError, match="score-pool"):
        AL.scores_for(ws, 1, "1sess", np.array([1, 2]))
    AL.save_scores(path, [1, 2], [0.1, 0.9], [0.2, 0.3], [2], "run", 1, 1)
    assert AL.scores_for(ws, 1, "1sess", np.array([1, 2]))["complete"]
    with pytest.raises(ValueError, match="lacks 1"):
        AL.scores_for(ws, 1, "1sess", np.array([1, 2, 3]))
    path.write_bytes(b"cut off")                                 # damaged upload
    assert AL.load_scores(path) is None
    assert AL.scores_path(ws, 1, "1sess", 600).name.endswith("-n600.npz")


# -- the training set -------------------------------------------------------------------
def scores_of(ids, hard):
    rp = np.where(np.isin(ids, hard), 0.05, 0.8).astype(np.float32)
    return {"image_ids": ids, "rank_pct": rp, "cos": np.zeros(len(ids), np.float32),
            "scorer_run": "subj01_1sess_lora_r16_seed0"}


def test_active_hardest_selects_the_worst_decoded_images():
    p, t = pool(), object_table()
    ids = AL.scorable_images(p)
    hard = ids[[1, 4, 9, 20, 33]]
    spec = TS.TrainSetSpec(kind="active", strategy="hardest", n_images=5)
    behav, info = TS.select_category_trials(p, t, spec, scores=scores_of(ids, hard))
    assert sorted(behav[:, 0].astype(int)) == sorted(hard.tolist())
    assert info["scorer_run"].startswith("subj01_1sess")
    assert sum(info["images_per_category"].values()) <= 5
    assert info["category_test_image_ids"] == [5, 6]             # animal-only tests
    assert spec.tag == "al-hardest-5-first-1sess-s0"
    with pytest.raises(ValueError, match="score-pool"):
        TS.select_category_trials(p, t, spec, scores=None)


def test_active_random_needs_no_scores_and_uses_the_same_pool():
    p, t = pool(), object_table()
    spec = TS.TrainSetSpec(kind="active", strategy="random", n_images=12)
    behav, _ = TS.select_category_trials(p, t, spec)
    chosen = behav[:, 0].astype(int)
    assert len(set(chosen)) == 12 and set(chosen) <= set(AL.scorable_images(p))
    assert "at random" in spec.describe()
    with pytest.raises(ValueError):
        TS.TrainSetSpec.from_dict({"kind": "active", "strategy": "easiest"})


# -- checks -----------------------------------------------------------------------------
class Cfg:
    subj = 1
    data_tag = "al-hardest-688-first-1sess-s0"
    train_set = {"kind": "active", "strategy": "hardest", "scorer": "1sess"}

    def train_set_description(self):
        return "active"


def test_next_stage_and_assets_check_wait_for_scores(ws):
    cfg = Cfg()
    assert K.next_stage(ws, cfg) == "score-pool"
    fails = [c for c in K._input_checks(ws, cfg, "assets", "1sess") if c.status == "fail"]
    assert [c.name for c in fails] == ["pool scores"]
    AL.save_scores(AL.scores_path(ws, 1, "1sess"), [1], [0.5], [0.1], [1], "r", 1, 1)
    assert K.next_stage(ws, cfg) == "assets"
    assert not [c for c in K._input_checks(ws, cfg, "assets", "1sess") if c.status == "fail"]
    cfg.train_set = {"kind": "active", "strategy": "random"}
    assert not K._needs_scores(cfg)
