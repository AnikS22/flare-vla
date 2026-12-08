"""FLARE probe: labels, model, and training/evaluation loops.

The probe reads one frozen-policy hidden-state vector per control step and
predicts (1) a failure logit, (2) normalized time-to-failure and (3) a 3-d
end-effector correction in metres.

Labels: every step of a failed rollout is labelled 1 and every step of a
successful rollout 0 (trajectory-level labels broadcast to steps). Correction
labels are differences between a matched successful trajectory and the failed
one (``teleport`` = progress-aligned, ``recovery`` = monotonic forward match).

Moved here unchanged from ``scripts/train_eef_correction_mlp.py`` and
``scripts/recovery_conditioned_labels.py`` so that training, evaluation and
the tests share one implementation.
"""

from collections import defaultdict
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.interpolate import interp1d
from sklearn.metrics import accuracy_score, r2_score, roc_auc_score
from torch.utils.data import Dataset

DIM_NAMES_EEF = ["X", "Y", "Z"]
CORRECTION_THRESHOLD_M = 0.01  # 1cm — meaningful correction threshold


# ─── EEF Trajectory Extraction ───────────────────────────────────────────

def get_eef_trajectory(rollout):
    """Extract (T, 3) EEF position trajectory from a rollout."""
    robot_states = rollout.get("robot_states", [])
    eef_positions = []
    for rs in robot_states:
        if "eef_pos" in rs:
            eef_positions.append(np.array(rs["eef_pos"], dtype=np.float32))
    if not eef_positions:
        return None
    return np.array(eef_positions)  # (T, 3)


# ─── Trajectory Matching & Alignment ─────────────────────────────────────

def match_failure_to_success(failure_rollout, success_rollouts_by_task):
    """Find nearest-neighbor success trajectory by initial EEF position similarity."""
    tid = failure_rollout["task_id"]
    candidates = success_rollouts_by_task.get(tid, [])
    if not candidates:
        return None

    fail_eef = get_eef_trajectory(failure_rollout)
    if fail_eef is None or len(fail_eef) < 2:
        return None

    # Match by early trajectory similarity (first 20% of EEF positions)
    n_compare = max(1, int(0.2 * len(fail_eef)))
    fail_early = fail_eef[:n_compare]

    best_dist = float("inf")
    best_match = None

    for succ in candidates:
        succ_eef = get_eef_trajectory(succ)
        if succ_eef is None or len(succ_eef) < 2:
            continue

        n_succ = max(1, int(0.2 * len(succ_eef)))
        succ_early = succ_eef[:n_succ]

        # Resample to same length
        n_pts = min(len(fail_early), len(succ_early))
        f_resamp = fail_early[np.linspace(0, len(fail_early) - 1, n_pts).astype(int)]
        s_resamp = succ_early[np.linspace(0, len(succ_early) - 1, n_pts).astype(int)]

        dist = np.mean(np.linalg.norm(f_resamp - s_resamp, axis=1))
        if dist < best_dist:
            best_dist = dist
            best_match = succ

    return best_match


def compute_eef_corrections(fail_rollout, succ_rollout):
    """Compute Cartesian correction at each failure timestep.

    correction[t] = EEF_success(t) - EEF_failed(t)
    Aligned by progress (0→1) using interpolation.

    Returns (T_fail, 3) correction vectors in meters.
    """
    fail_eef = get_eef_trajectory(fail_rollout)
    succ_eef = get_eef_trajectory(succ_rollout)

    if fail_eef is None or succ_eef is None:
        return None

    T_fail = len(fail_eef)
    T_succ = len(succ_eef)

    succ_progress = np.linspace(0, 1, T_succ)
    fail_progress = np.linspace(0, 1, T_fail)

    corrections = np.zeros((T_fail, 3), dtype=np.float32)
    for dim in range(3):
        interpolator = interp1d(succ_progress, succ_eef[:, dim],
                                kind="linear", fill_value="extrapolate")
        succ_at_fail_time = interpolator(fail_progress)
        corrections[:, dim] = succ_at_fail_time - fail_eef[:, dim]

    return corrections


def compute_eef_corrections_for_mode(fail_rollout, succ_rollout, label_mode: str = "teleport"):
    """Dispatch correction labels: ``teleport`` (progress-aligned) or ``recovery``."""
    if label_mode == "teleport":
        return compute_eef_corrections(fail_rollout, succ_rollout)
    if label_mode == "recovery":
        return compute_recovery_corrections(fail_rollout, succ_rollout)
    raise ValueError(f"Unknown label_mode={label_mode!r}; use 'teleport' or 'recovery'")


# ─── Sample Preparation ──────────────────────────────────────────────────

def prepare_samples(rollouts, success_by_task, subsample_chunks=False, label_mode="teleport"):
    """Build per-step samples with Cartesian EEF correction labels.

    Args:
        rollouts: list of rollout dicts
        success_by_task: dict mapping task_id → list of success rollouts
        subsample_chunks: If True, only keep the FIRST timestep of each
            action chunk (i.e., where the feature vector changes).
            This removes duplicated features from chunked policies
            (e.g., ACT with 8-step chunks) and prevents inflated metrics.
            The label at the chunk boundary is the label for the moment
            the new latent state was generated — the only honest sample.
    """
    samples = {
        "hidden_states": [],
        "labels": [],           # 1=failure, 0=success
        "corrections": [],      # (3,) Cartesian correction in meters
        "ttf": [],
        "task_ids": [],
        "rollout_ids": [],
    }

    n_matched = 0
    n_unmatched = 0
    n_total_steps = 0
    n_kept_steps = 0

    for ri, r in enumerate(rollouts):
        feats = np.array(r["features"])
        is_fail = not r["success"]
        eef = get_eef_trajectory(r)

        if eef is None:
            continue

        T = min(len(feats), len(eef))

        if is_fail:
            match = match_failure_to_success(r, success_by_task)
            if match is not None:
                corrections = compute_eef_corrections_for_mode(r, match, label_mode)
                if corrections is None:
                    n_unmatched += 1
                    continue
                corrections = corrections[:T]
                n_matched += 1
            else:
                n_unmatched += 1
                continue
        else:
            corrections = np.zeros((T, 3), dtype=np.float32)

        prev_feat = None
        for t in range(T):
            n_total_steps += 1
            cur_feat = feats[t]

            # Chunk subsampling: skip if feature is identical to previous
            if subsample_chunks and prev_feat is not None:
                if np.array_equal(cur_feat, prev_feat):
                    continue
            prev_feat = cur_feat

            n_kept_steps += 1
            ttf = (T - 1 - t) / max(T - 1, 1) if is_fail else 1.0

            samples["hidden_states"].append(cur_feat)
            samples["labels"].append(1.0 if is_fail else 0.0)
            samples["corrections"].append(corrections[t])
            samples["ttf"].append(ttf)
            samples["task_ids"].append(r["task_id"])
            samples["rollout_ids"].append(ri)

    print(f"    Matched: {n_matched} failure rollouts | Skipped: {n_unmatched}")
    if subsample_chunks:
        print(f"    Chunk subsampling: {n_total_steps} → {n_kept_steps} steps "
              f"({n_kept_steps/max(n_total_steps,1)*100:.1f}% kept, "
              f"{n_total_steps - n_kept_steps} duplicates removed)")
    return {k: np.array(v) for k, v in samples.items()}


# ─── Model ────────────────────────────────────────────────────────────────

class EEFCorrectionMLP(nn.Module):
    """Predicts Cartesian EEF corrections from VLA hidden states.

    Output is (dx, dy, dz) in meters — universal across embodiments.

    Architecture (v4 — shortcut-learning fix):
      1. LayerNorm on raw embeddings  → tames extreme activations
      2. 4096 → 256 → 128 → 64 bottleneck  (hardcoded)
      3. GELU + Dropout(0.3) throughout
      4. Three heads: fail (1), ttf (1), correction (3)
    """
    HIDDEN_DIM = 256  # hardcoded — prevents capacity overshoot

    def __init__(self, input_dim=4096):
        super().__init__()
        h = self.HIDDEN_DIM
        # ── Input normalisation (tame frozen VLA activations) ──
        self.input_norm = nn.LayerNorm(input_dim)
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, h),
            nn.LayerNorm(h),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(h, h // 2),
            nn.LayerNorm(h // 2),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(h // 2, h // 4),
            nn.LayerNorm(h // 4),
            nn.GELU(),
            nn.Dropout(0.3),
        )
        feat = h // 4  # 64

        self.fail_head = nn.Linear(feat, 1)
        self.ttf_head = nn.Linear(feat, 1)
        self.correction_head = nn.Linear(feat, 3)  # dx, dy, dz in meters

    def forward(self, x):
        x = self.input_norm(x)
        feat = self.encoder(x)
        return {
            "will_fail": self.fail_head(feat).squeeze(-1),
            "ttf": self.ttf_head(feat).squeeze(-1),
            "correction": self.correction_head(feat),  # (B, 3)
        }


# ─── Dataset ─────────────────────────────────────────────────────────────

class EEFCorrectionDataset(Dataset):
    """Dataset with optional Gaussian noise augmentation on inputs."""

    def __init__(self, hidden_states, labels, corrections, ttf,
                 noise_std=0.0, training=False):
        self.x = torch.FloatTensor(hidden_states)
        self.labels = torch.FloatTensor(labels)
        self.corrections = torch.FloatTensor(corrections)
        self.ttf = torch.FloatTensor(ttf)
        self.noise_std = noise_std
        self.training = training

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        x = self.x[idx]
        # Input noise augmentation — prevents memorising exact hidden states
        if self.training and self.noise_std > 0:
            x = x + torch.randn_like(x) * self.noise_std
        return x, self.labels[idx], self.corrections[idx], self.ttf[idx]


# ─── Training ─────────────────────────────────────────────────────────────

def train_epoch(model, loader, optimizer, device,
                corr_mag_penalty=0.1):
    """One training epoch (v4 — shortcut-learning fixes).

    Key changes vs v3:
      • **Dynamic per-batch pos_weight** for BCEWithLogitsLoss — prevents
        the classifier from memorising the dataset-wide failure prior.
      • **HuberLoss(δ=0.1)** for corrections — prevents gradient
        explosions on OOD states with slightly different embeddings.
      • **Correction magnitude L2 penalty** on success samples — pushes
        safe-trajectory predictions toward zero.
    """
    model.train()
    total_loss = 0
    total_items = 0
    loss_parts = {"fail": 0.0, "ttf": 0.0, "corr": 0.0, "mag_pen": 0.0}
    huber = nn.HuberLoss(delta=0.1)

    for x, labels, corrections, ttf in loader:
        x, labels = x.to(device), labels.to(device)
        corrections, ttf = corrections.to(device), ttf.to(device)
        out = model(x)

        # ── Classification: dynamic per-batch pos_weight ──
        n_pos = (labels > 0.5).sum().float()
        n_neg = (labels <= 0.5).sum().float()
        pw = (n_neg / n_pos.clamp(min=1)).clamp(max=10.0)
        fail_crit = nn.BCEWithLogitsLoss(
            pos_weight=pw.unsqueeze(0))
        loss_fail = fail_crit(out["will_fail"], labels)

        fail_mask = labels > 0.5
        loss_ttf = (F.mse_loss(out["ttf"][fail_mask], ttf[fail_mask])
                    if fail_mask.sum() > 0
                    else torch.tensor(0.0, device=device))

        # ── Regression: Huber(δ=0.1) — robust to outlier corrections ──
        loss_corr = huber(out["correction"], corrections)

        # ── Magnitude penalty on success samples (correction → 0) ──
        safe_mask = ~fail_mask
        if safe_mask.sum() > 0 and corr_mag_penalty > 0:
            safe_pred = out["correction"][safe_mask]  # (N_safe, 3)
            loss_mag = torch.mean(safe_pred.pow(2))   # L2 magnitude
        else:
            loss_mag = torch.tensor(0.0, device=device)

        loss = (loss_fail
                + 0.5 * loss_ttf
                + 2.0 * loss_corr
                + corr_mag_penalty * loss_mag)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        bs = len(x)
        total_loss += loss.item() * bs
        total_items += bs
        loss_parts["fail"] += loss_fail.item() * bs
        loss_parts["ttf"] += loss_ttf.item() * bs
        loss_parts["corr"] += loss_corr.item() * bs
        loss_parts["mag_pen"] += loss_mag.item() * bs

    n = max(total_items, 1)
    return (total_loss / n,
            {k: v / n for k, v in loss_parts.items()})


@torch.no_grad()
def evaluate(model, loader, device, threshold=CORRECTION_THRESHOLD_M):
    model.eval()
    preds = defaultdict(list)
    targets = defaultdict(list)

    for x, labels, corrections, ttf in loader:
        x = x.to(device)
        out = model(x)
        preds["fail"].extend(torch.sigmoid(out["will_fail"]).cpu().numpy())
        targets["fail"].extend(labels.numpy())
        preds["ttf"].extend(out["ttf"].cpu().numpy())
        targets["ttf"].extend(ttf.numpy())
        preds["corr"].extend(out["correction"].cpu().numpy())
        targets["corr"].extend(corrections.numpy())

    res = {}

    # Failure
    fp, fl = np.array(preds["fail"]), np.array(targets["fail"])
    res["fail_auc"] = roc_auc_score(fl, fp) if len(np.unique(fl)) > 1 else 0.5
    res["fail_acc"] = accuracy_score(fl, (fp > 0.5).astype(int)) if len(np.unique(fl)) > 1 else 0.5

    # TTF
    tp, tl = np.array(preds["ttf"]), np.array(targets["ttf"])
    fm = fl > 0.5
    if fm.sum() > 10:
        res["ttf_r2"] = r2_score(tl[fm], tp[fm])
        c = np.corrcoef(tl[fm], tp[fm])[0, 1]
        res["ttf_corr"] = float(c) if not np.isnan(c) else 0.0
    else:
        res["ttf_r2"] = 0.0
        res["ttf_corr"] = 0.0

    # Correction
    pc, tc = np.array(preds["corr"]), np.array(targets["corr"])  # (N, 3)

    if fm.sum() > 10:
        # Cosine similarity (failure only)
        pn = np.linalg.norm(pc[fm], axis=1, keepdims=True) + 1e-8
        tn = np.linalg.norm(tc[fm], axis=1, keepdims=True) + 1e-8
        cos = np.sum((pc[fm] / pn) * (tc[fm] / tn), axis=1)
        res["cosine_sim"] = float(np.mean(cos))
        res["cosine_sim_median"] = float(np.median(cos))

        # Magnitude
        pm, tm = np.linalg.norm(pc[fm], axis=1), np.linalg.norm(tc[fm], axis=1)
        res["mag_r2"] = r2_score(tm, pm)
        c = np.corrcoef(pm, tm)[0, 1]
        res["mag_corr"] = float(c) if not np.isnan(c) else 0.0

        # Euclidean error (in meters)
        errors = np.linalg.norm(pc[fm] - tc[fm], axis=1)
        res["mean_error_m"] = float(np.mean(errors))
        res["median_error_m"] = float(np.median(errors))
    else:
        for k in ["cosine_sim", "cosine_sim_median", "mag_r2", "mag_corr",
                   "mean_error_m", "median_error_m"]:
            res[k] = 0.0

    # Per-axis metrics
    for i, d in enumerate(DIM_NAMES_EEF):
        p, t = pc[:, i], tc[:, i]

        if fm.sum() > 10:
            res[f"{d}_r2"] = r2_score(t[fm], p[fm])
            c = np.corrcoef(t[fm], p[fm])[0, 1]
            res[f"{d}_corr"] = float(c) if not np.isnan(c) else 0.0

        # "Needs correction?" binary AUC
        needs = (np.abs(t) > threshold).astype(int)
        if len(np.unique(needs)) > 1:
            res[f"{d}_needs_auc"] = roc_auc_score(needs, np.abs(p))
        else:
            res[f"{d}_needs_auc"] = 0.5

        # Direction accuracy (among significant corrections)
        sig_mask = np.abs(t) > threshold
        if sig_mask.sum() > 10:
            true_dir = (t[sig_mask] > 0).astype(int)
            pred_dir = (p[sig_mask] > 0).astype(int)
            if len(np.unique(true_dir)) > 1:
                res[f"{d}_dir_acc"] = accuracy_score(true_dir, pred_dir)
                res[f"{d}_dir_auc"] = roc_auc_score(true_dir, p[sig_mask])
            else:
                res[f"{d}_dir_acc"] = 0.5
                res[f"{d}_dir_auc"] = 0.5
        else:
            res[f"{d}_dir_acc"] = 0.5
            res[f"{d}_dir_auc"] = 0.5

    return res


# ─── Recovery-conditioned labels ─────────────────────────────────────────

def monotonic_recovery_indices(
    fail_eef: np.ndarray,
    succ_eef: np.ndarray,
) -> np.ndarray:
    """Greedy monotonic forward indices ``s_t`` on the success polyline.

    For each failure timestep, search ``s in [s_{t-1}, T_succ-1]`` for the
    success index minimizing ``||p_fail[t] - p_succ[s]||``. Monotonicity prevents
    rewinding along the reference recovery path.
    """
    fail_eef = np.asarray(fail_eef, dtype=np.float32)
    succ_eef = np.asarray(succ_eef, dtype=np.float32)
    t_fail = len(fail_eef)
    t_succ = len(succ_eef)
    if t_fail == 0 or t_succ == 0:
        return np.zeros(t_fail, dtype=np.int64)

    s_idx = 0
    indices = np.zeros(t_fail, dtype=np.int64)
    for t in range(t_fail):
        window = succ_eef[s_idx:]
        if len(window) == 0:
            indices[t] = t_succ - 1
            continue
        rel = int(np.argmin(np.linalg.norm(window - fail_eef[t], axis=1)))
        s_idx = min(s_idx + rel, t_succ - 1)
        indices[t] = s_idx
    return indices


def compute_recovery_corrections(
    fail_rollout: dict,
    succ_rollout: dict,
) -> Optional[np.ndarray]:
    """Recovery-conditioned corrections ``(T_fail, 3)`` in meters."""
    fail_eef = get_eef_trajectory(fail_rollout)
    succ_eef = get_eef_trajectory(succ_rollout)
    if fail_eef is None or succ_eef is None:
        return None

    indices = monotonic_recovery_indices(fail_eef, succ_eef)
    target = succ_eef[indices]
    return (target - fail_eef).astype(np.float32)
