import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from flare import reproduce
from flare.probe import (
    EEFCorrectionDataset,
    EEFCorrectionMLP,
    evaluate,
    prepare_samples,
    train_epoch,
)
from flare.stats import holm_adjusted_pvalues, tost_two_proportion, wilson_ci


def test_probe_forward_shapes():
    model = EEFCorrectionMLP(input_dim=32).eval()
    out = model(torch.randn(5, 32))
    assert out["will_fail"].shape == (5,)
    assert out["ttf"].shape == (5,)
    assert out["correction"].shape == (5, 3)


@pytest.mark.parametrize("dim, n_params", [(4096, 1_099_397), (256, 108_677)])
def test_probe_size_matches_saved_runs(dim, n_params):
    # model_params recorded in results/probe_training/*/results.json for OpenVLA and ACT
    assert sum(p.numel() for p in EEFCorrectionMLP(dim).parameters()) == n_params


def _synthetic(n=512, dim=16, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n).astype(np.float32)
    x = rng.normal(size=(n, dim)).astype(np.float32)
    x[:, 0] += 3.0 * y  # failure signal in one direction
    corr = np.zeros((n, 3), np.float32)
    ttf = np.where(y > 0, rng.uniform(size=n), 1.0).astype(np.float32)
    return x, y, corr, ttf


def test_training_reduces_loss_and_separates_classes():
    torch.manual_seed(0)
    x, y, corr, ttf = _synthetic()
    loader = DataLoader(EEFCorrectionDataset(x, y, corr, ttf, training=True), batch_size=64, shuffle=True)
    model = EEFCorrectionMLP(input_dim=x.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    losses = [train_epoch(model, loader, opt, "cpu")[0] for _ in range(15)]
    assert losses[-1] < 0.7 * losses[0]
    res = evaluate(model, DataLoader(EEFCorrectionDataset(x, y, corr, ttf), batch_size=128), "cpu")
    assert res["fail_auc"] > 0.95


def _rollout(success, feats, task_id=0):
    t = len(feats)
    eef = [{"eef_pos": [0.01 * i, 0.0, 0.0 if success else 0.05]} for i in range(t)]
    return {"features": feats, "success": success, "task_id": task_id, "robot_states": eef}


def test_prepare_samples_labels_and_chunk_subsampling():
    succ = _rollout(True, np.arange(6, dtype=np.float32)[:, None].repeat(4, 1))
    chunked = np.repeat(np.eye(4, dtype=np.float32)[:3], 2, axis=0)  # 3 chunks of 2 identical steps
    fail = _rollout(False, chunked)
    s = prepare_samples([succ, fail], {0: [succ]})
    assert s["labels"].tolist() == [0.0] * 6 + [1.0] * 6
    assert np.all(np.diff(s["ttf"][6:]) < 0)  # time-to-failure decreases along a failed rollout
    assert np.allclose(s["corrections"][6:, 2], -0.05)  # success z minus failure z
    sub = prepare_samples([fail], {0: [succ]}, subsample_chunks=True)
    assert len(sub["labels"]) == 3


def test_wilson_ci_known_value():
    lo, hi = wilson_ci(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-4) and hi == pytest.approx(0.5962, abs=1e-4)
    assert wilson_ci(0, 10)[0] == 0.0


def test_tost_and_holm():
    assert tost_two_proportion(5000, 10000, 5000, 10000, delta=0.02)["equivalent"]
    assert not tost_two_proportion(6000, 10000, 5000, 10000, delta=0.02)["equivalent"]
    assert holm_adjusted_pvalues([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_evaluate_perfect_separation():
    x = np.array([[0.0], [0.0], [1.0], [1.0]], np.float32)
    y = np.array([0, 0, 1, 1], np.float32)
    model = torch.nn.Module()
    model.forward = lambda inp: {"will_fail": (inp[:, 0] * 10 - 5), "ttf": inp[:, 0],
                                 "correction": torch.zeros(len(inp), 3)}
    model.eval = lambda: model
    loader = DataLoader(EEFCorrectionDataset(x, y, np.zeros((4, 3), np.float32), np.ones(4, np.float32)))
    assert evaluate(model, loader, "cpu")["fail_auc"] == 1.0


def test_reproduce_small_slice():
    out = reproduce.main(["--max-files", "3"])
    rows = out["headline"]["rows"]
    assert out["n_files"] == 3
    assert rows["vanilla"]["eps"] > 0 and 0 <= rows["vanilla"]["pct"] <= 100


def test_reproduce_full_matches_committed_counts():
    # Regression check on the committed eval JSONs: these counts are what the README table reports.
    rows = reproduce.main([])["headline"]["rows"]
    assert (rows["vanilla"]["succ"], rows["vanilla"]["eps"]) == (5205, 10000)
    assert (rows["steering"]["succ"], rows["steering"]["eps"]) == (5174, 10000)
    assert (rows["latent_jiggle"]["succ"], rows["latent_jiggle"]["eps"]) == (5142, 9720)
