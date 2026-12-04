"""Reusing rows and CLIP targets another training set already has (assets / precompute).

The point is speed, but the rule is: never reuse anything that is not exactly what a
fresh fetch would give. These tests fake the remote source, so no network is needed.
"""
import numpy as np
import pytest

from mindeye_lora import assets as A
from mindeye_lora.reuse import embedding_donors, reuse_embeddings

SOURCE = np.arange(100 * 4, dtype=np.float32).reshape(100, 4)   # the "remote" file


@pytest.fixture
def fetched(monkeypatch):
    log = []

    def fake_gather(filename, indices, local_copy, cache_path=None):
        idx = np.asarray(indices)
        log.append(sorted(idx.tolist()))
        return SOURCE[idx].copy()

    monkeypatch.setattr(A, "gather_rows", fake_gather)
    return log


def donor(tmp_path, tag, rows, values=None):
    np.save(tmp_path / f"subj01_voxel_trials_{tag}.npy", np.asarray(rows))
    np.save(tmp_path / f"subj01_voxels_{tag}.npy",
            SOURCE[rows] if values is None else values)


def test_reuses_what_exists_and_fetches_only_the_rest(tmp_path, fetched):
    donor(tmp_path, "cat-a", [5, 7, 9, 11])
    donor(tmp_path, "1sess", [1, 2, 3])
    donor(tmp_path, "new", [50])                       # this set's own old file: ignored
    want = np.array([1, 3, 5, 9, 11, 20, 21])
    pairs = A.donor_files(tmp_path, 1, "voxel_trials", "voxels", "new")
    assert len(pairs) == 2
    out = A.gather_reusing("betas.h5", want, None, None, pairs)
    assert np.array_equal(out, SOURCE[want])
    assert fetched[-1] == [20, 21]                     # only the missing rows streamed


def test_mismatching_donor_is_never_used(tmp_path, fetched):
    rows = [5, 7, 9]
    donor(tmp_path, "stale", rows, values=SOURCE[rows] + 1.0)    # e.g. other preprocessing
    want = np.array([5, 7, 9, 30])
    out = A.gather_reusing("betas.h5", want, None, None,
                           A.donor_files(tmp_path, 1, "voxel_trials", "voxels", "x"))
    assert np.array_equal(out, SOURCE[want])
    assert fetched[-1] == [5, 7, 9, 30]                # everything fetched fresh


def test_unreadable_donor_is_skipped(tmp_path, fetched):
    (tmp_path / "subj01_voxel_trials_bad.npy").write_bytes(b"truncated")
    (tmp_path / "subj01_voxels_bad.npy").write_bytes(b"truncated")
    want = np.array([3, 4])
    out = A.gather_reusing("betas.h5", want, None, None,
                           A.donor_files(tmp_path, 1, "voxel_trials", "voxels", "x"))
    assert np.array_equal(out, SOURCE[want])


def test_resume_cache_is_correct_for_unsorted_indices(tmp_path):
    # an interrupted fetch must resume with the right rows whatever the index order
    class Flaky(A.RemoteH5):
        key = "k"

        def __init__(self, fail_after):
            self.filename, self.calls, self.fail_after = "x.h5", 0, fail_after
            self._h5 = {"k": SOURCE}

        def read_chunk(self, chunk):
            self.calls += 1
            if self.calls > self.fail_after:
                raise RuntimeError("connection lost")
            return SOURCE[chunk]

    idx = np.array([40, 3, 77, 12, 5, 60, 1])
    cache = tmp_path / "fetch.npz"
    with pytest.raises(RuntimeError):
        Flaky(fail_after=2).take(idx, batch=2, cache_path=cache)
    with np.load(cache) as z:                          # the 4 rows fetched so far
        assert int(z["done"]) == 4
        assert np.array_equal(z["rows"], SOURCE[np.sort(idx)[:4]])
    out = Flaky(fail_after=99).take(idx, batch=2, cache_path=cache)
    assert np.array_equal(out, SOURCE[idx])


# -- CLIP targets ------------------------------------------------------------------------
def emb_set(d, tag, ids, emb=None, img=None):
    ids = np.asarray(ids)
    np.save(d / f"subj01_coco_idx_{tag}.npy", ids)
    np.save(d / f"subj01_images_{tag}.npy",
            (ids[:, None, None, None] * np.ones((1, 3, 2, 2)) if img is None else img)
            .astype(np.float16))
    if emb is not False:
        np.save(d / f"subj01_clip_{tag}.npy",
                (ids[:, None, None] * np.ones((1, 2, 3)) if emb is None else emb)
                .astype(np.float16))


def test_clip_targets_copied_when_every_image_is_known(tmp_path):
    emb_set(tmp_path, "1sess", [1, 2, 3, 4])           # test images
    emb_set(tmp_path, "cat-700", [3, 4, 10, 11, 12])   # the 700-image run
    emb_set(tmp_path, "smoke", [2, 4, 11, 12], emb=False)
    out = tmp_path / "subj01_clip_smoke.npy"
    ok = reuse_embeddings(tmp_path / "subj01_images_smoke.npy",
                          tmp_path / "subj01_coco_idx_smoke.npy", out,
                          embedding_donors(tmp_path, 1, "smoke"))
    assert ok
    e = np.load(out)
    assert e.shape == (4, 2, 3)
    assert np.array_equal(e[:, 0, 0], [2, 4, 11, 12])


def test_clip_targets_not_copied_if_an_image_is_missing_or_differs(tmp_path):
    emb_set(tmp_path, "cat-700", [3, 4, 10])
    emb_set(tmp_path, "smoke", [3, 4, 99], emb=False)  # 99 unknown
    out = tmp_path / "subj01_clip_smoke.npy"
    args = (tmp_path / "subj01_images_smoke.npy", tmp_path / "subj01_coco_idx_smoke.npy", out)
    assert not reuse_embeddings(*args, embedding_donors(tmp_path, 1, "smoke"))
    assert not out.exists()

    emb_set(tmp_path, "smoke", [3, 4], emb=False,
            img=np.full((2, 3, 2, 2), 7.0))            # same ids, different pixels
    assert not reuse_embeddings(*args, embedding_donors(tmp_path, 1, "smoke"))
    assert not out.exists()
